"""Forecasting helpers extracted from notebooks/02_store_item_demand_forecast.ipynb."""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Literal, overload

import pandas as pd

if TYPE_CHECKING:
    from prophet import Prophet

Forecaster = Callable[[pd.DataFrame, int], pd.DataFrame]
SeasonalityMode = Literal["additive", "multiplicative"]
YearlySeasonality = bool | int | Literal["auto"]


@overload
def fit_forecast(
    df: pd.DataFrame,
    periods: int = ...,
    return_model: Literal[False] = ...,
    add_holidays: bool = ...,
    monthly_steps: bool = ...,
    seasonality_mode: SeasonalityMode = ...,
    yearly_seasonality: YearlySeasonality = ...,
) -> pd.DataFrame: ...


@overload
def fit_forecast(
    df: pd.DataFrame,
    periods: int = ...,
    *,
    return_model: Literal[True],
    add_holidays: bool = ...,
    monthly_steps: bool = ...,
    seasonality_mode: SeasonalityMode = ...,
    yearly_seasonality: YearlySeasonality = ...,
) -> tuple[Prophet, pd.DataFrame]: ...


def fit_forecast(
    df: pd.DataFrame,
    periods: int = 90,
    return_model: bool = False,
    add_holidays: bool = False,
    monthly_steps: bool = False,
    seasonality_mode: SeasonalityMode = "additive",
    yearly_seasonality: YearlySeasonality = "auto",
) -> pd.DataFrame | tuple[Prophet, pd.DataFrame]:
    """Fit a Prophet model on one series and forecast ``periods`` days ahead.

    Args:
        df: DataFrame with a ``date`` column and a ``sales`` column.
        periods: Number of future days to predict.
        return_model: If True, return ``(model, forecast)`` instead of just the forecast,
            so callers can use the fitted model (e.g. :func:`plot_components`).
        add_holidays: If True, add Prophet's built-in US holidays before fitting. The
            forecast then has a ``holidays`` column with the combined holiday effect.
        monthly_steps: If True, add one 0/1 regressor per calendar month (see
            :func:`month_dummies`), so the model can fit a sharp level change at a month
            boundary (e.g. the drop on 1 December) that smooth yearly seasonality blurs.
            Months are known in advance, so this is safe to use for real forecasts.
        seasonality_mode: ``"additive"`` (Prophet's default) or ``"multiplicative"``.
            Applies to the weekly/yearly seasonality and to the month regressors, so with
            ``"multiplicative"`` a month step is a percentage of the trend level rather
            than a fixed number of units.
        yearly_seasonality: Passed to ``Prophet(yearly_seasonality=...)``: ``"auto"``
            (Prophet's default, 10 Fourier terms on 2+ years of data), ``False`` to turn the
            smooth yearly curve off, or an int for that many Fourier terms (fewer = smoother).
            Useful with ``monthly_steps=True``, where the month steps already carry most of
            the yearly shape and the Fourier curve can overlap them.

    Returns:
        Prophet's forecast frame (``ds``, ``yhat``, ``yhat_lower``, ...) covering
        the history plus ``periods`` future days, or ``(model, forecast)``.
    """
    if seasonality_mode not in ("additive", "multiplicative"):
        raise ValueError(f"seasonality_mode must be 'additive' or 'multiplicative', got {seasonality_mode!r}")
    if not (
        yearly_seasonality == "auto"
        or isinstance(yearly_seasonality, bool)
        or (isinstance(yearly_seasonality, int) and yearly_seasonality > 0)
    ):
        raise ValueError(f"yearly_seasonality must be 'auto', a bool or a positive int, got {yearly_seasonality!r}")
    from prophet import Prophet  # imported lazily so helpers work without it

    series = df.rename(columns={"date": "ds", "sales": "y"})[["ds", "y"]]
    model = Prophet(seasonality_mode=seasonality_mode, yearly_seasonality=yearly_seasonality)
    if add_holidays:
        model.add_country_holidays(country_name="US")
    if monthly_steps:
        dummies = month_dummies(series["ds"])
        for name in dummies.columns:
            model.add_regressor(name, mode=seasonality_mode)
        series = pd.concat([series.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
    model.fit(series)
    future = model.make_future_dataframe(periods=periods)
    if monthly_steps:
        future = pd.concat([future, month_dummies(future["ds"])], axis=1)
    forecast = model.predict(future)
    return (model, forecast) if return_model else forecast


def fit_monthly_forecast(df: pd.DataFrame, periods: int = 90) -> pd.DataFrame:
    """The project's default forecaster: Prophet with multiplicative month-of-year steps.

    Same as ``fit_forecast(df, periods, monthly_steps=True, seasonality_mode="multiplicative")``.
    On all 500 store-item series this beat plain Prophet on 436/500 (median WAPE 12.2% -> 11.5%);
    see the README's "Why monthly steps?" section.
    """
    return fit_forecast(df, periods, monthly_steps=True, seasonality_mode="multiplicative")


def month_dummies(dates: pd.Series) -> pd.DataFrame:
    """One 0/1 column per calendar month, ``month_2`` .. ``month_12``.

    January is the baseline (all zeros) so the columns aren't collinear with Prophet's
    intercept. The index is reset, so the result lines up row by row with ``dates``.
    """
    months = pd.to_datetime(pd.Series(dates)).dt.month.reset_index(drop=True)
    return pd.DataFrame({f"month_{m}": (months == m).astype(float) for m in range(2, 13)})


def summarize_change(history: pd.DataFrame, forecast: pd.DataFrame, window: int = 90) -> dict[str, float]:
    """Compare the last ``window`` days of history with the forecast tail."""
    past_mean = float(history.tail(window)["sales"].mean())
    future_mean = float(forecast.tail(window)["yhat"].mean())
    return {
        "past_sales": round(past_mean, 2),
        "forecasted_sales": round(future_mean, 2),
        "change": round(future_mean - past_mean, 2),
    }


def select_series(data: pd.DataFrame, store: int, item: int) -> pd.DataFrame:
    """Return the ``date``/``sales`` rows for one store-item pair, sorted by date."""
    mask = (data["store"] == store) & (data["item"] == item)
    if not mask.any():
        raise ValueError(f"no rows for store={store}, item={item}")
    return data.loc[mask, ["date", "sales"]].sort_values("date").reset_index(drop=True)


def select_product(data: pd.DataFrame, product: str) -> pd.DataFrame:
    """Return daily ``date``/``sales`` totals for one product, summed over regions.

    ``data`` has the columns of ``data/sales_data.csv``: ``Date``, ``Product``, ``Region``, ``Units_Sold``.
    """
    rows = data[data["Product"] == product]
    if rows.empty:
        raise ValueError(f"no rows for product={product!r}")
    daily = rows.groupby("Date")["Units_Sold"].sum()
    return daily.rename("sales").rename_axis("date").reset_index()


def build_forecast_summary(
    data: pd.DataFrame,
    store: int,
    items: Iterable[int],
    periods: int = 90,
    forecaster: Forecaster | None = None,
) -> pd.DataFrame:
    """Forecast each item in ``store`` and tabulate past vs forecasted mean sales.

    This is the per-item loop from the notebook. ``forecaster`` defaults to
    :func:`fit_monthly_forecast` (Prophet with multiplicative monthly steps); pass
    :func:`fit_forecast` for plain Prophet. Tests pass a cheap stand-in instead.

    Returns:
        Columns ``Item ID``, ``Past Sales``, ``Forecasted Sales``, ``Change``,
        sorted by ``Change`` descending (the layout of
        ``outputs/store1_top5_forecast_summary.csv``).
    """
    fit = forecaster or fit_monthly_forecast
    rows = []
    for item in items:
        history = select_series(data, store, item)
        stats = summarize_change(history, fit(history, periods), window=periods)
        rows.append(
            {
                "Item ID": item,
                "Past Sales": stats["past_sales"],
                "Forecasted Sales": stats["forecasted_sales"],
                "Change": stats["change"],
            }
        )
    summary = pd.DataFrame(rows, columns=["Item ID", "Past Sales", "Forecasted Sales", "Change"])
    return summary.sort_values("Change", ascending=False).reset_index(drop=True)


def top_n_items(summary: pd.DataFrame, n: int = 5, by: str = "Forecasted Sales") -> pd.DataFrame:
    """Return the ``n`` rows of ``summary`` with the largest ``by`` value, descending.

    The default ``by`` is a column of :func:`build_forecast_summary`'s output.
    """
    return summary.sort_values(by=by, ascending=False).head(n).reset_index(drop=True)


def mape(actual: pd.Series, predicted: pd.Series) -> float:
    """Mean absolute percentage error (%), ignoring points where ``actual`` is zero."""
    mask = actual != 0
    return float(((actual[mask] - predicted[mask]).abs() / actual[mask].abs()).mean() * 100)


def wape(actual: pd.Series, predicted: pd.Series) -> float:
    """Weighted absolute percentage error (%): ``sum(|actual - predicted|) / sum(|actual|) * 100``.

    Unlike :func:`mape`, each day is weighted by its volume, so a few low-sales days can't
    blow the score up. It also handles zero-sales days without dropping them.
    """
    total = float(actual.abs().sum())
    if total == 0:
        raise ValueError("wape is undefined when every actual value is zero")
    return float((actual - predicted).abs().sum() / total * 100)


def mase(actual: pd.Series, predicted: pd.Series, history: pd.Series, season: int = 7) -> float:
    """Mean absolute scaled error: the forecast's MAE divided by a seasonal-naive MAE on ``history``.

    The scale is ``mean(|history[t] - history[t - season]|)``, the average miss when each day is
    predicted with the value one season earlier. ``history`` must be the training data only, so
    the holdout can't leak into the scale. Below 1.0 means a smaller miss than that reference.

    The reference always looks just one season back, so it is stricter than a seasonal-naive
    forecast that repeats the last week over a long holdout. That baseline can score above 1.0.
    """
    if season < 1:
        raise ValueError(f"season must be at least 1, got {season}")
    if len(history) <= season:
        raise ValueError(f"mase needs more than {season} history points, got {len(history)}")
    values = history.reset_index(drop=True)
    scale = float((values - values.shift(season)).abs().mean())
    if scale == 0:
        raise ValueError("mase is undefined when history repeats exactly every season")
    return float((actual - predicted).abs().mean() / scale)


def poisson_mad(lam: float) -> float:
    """Mean absolute deviation ``E|Y - lam|`` of a Poisson(``lam``) variable.

    Uses the exact closed form ``2 * exp(-lam) * lam**(k + 1) / k!`` with ``k = floor(lam)``,
    computed in log space so large means don't overflow. For large ``lam`` it is close to
    ``sqrt(2 * lam / pi)``.
    """
    if lam < 0:
        raise ValueError(f"lam must be non-negative, got {lam}")
    if lam == 0:
        return 0.0
    k = math.floor(lam)
    return 2 * math.exp(-lam + (k + 1) * math.log(lam) - math.lgamma(k + 1))


def poisson_wape_floor(expected: pd.Series) -> float:
    """Lowest WAPE (%) a forecast can expect if daily sales are Poisson around ``expected``.

    Even a forecast that knew each day's true mean ``lam_t`` exactly would still miss by the
    Poisson noise, ``sum(E|Y_t - lam_t|) / sum(lam_t) * 100``. For a flat mean ``mu`` this is
    roughly ``sqrt(2 / (pi * mu)) * 100``, so it shrinks as volume grows. Real sales that are
    over-dispersed (noisier than Poisson) have a higher floor than this.
    """
    total = float(expected.sum())
    if total <= 0:
        raise ValueError("poisson_wape_floor needs a positive total expected volume")
    return float(sum(poisson_mad(float(lam)) for lam in expected) / total * 100)


def add_noise_floor(results: pd.DataFrame, data: pd.DataFrame, holdout: int = 90) -> pd.DataFrame:
    """Add Poisson noise-floor columns to :func:`backtest_all` results.

    The true daily means are unknown, so the holdout actuals are used as the plug-in estimate
    of ``lam_t`` (this keeps the weekly pattern in the floor).

    Adds ``holdout_mean_sales``, ``poisson_wape_floor`` and ``prophet_wape_over_floor``
    (Prophet's WAPE divided by the floor: 1.0 means it is as good as Poisson noise allows).
    """
    missing = {"store", "item", "prophet_wape"} - set(results.columns)
    if missing:
        raise ValueError(f"results is missing columns: {sorted(missing)}")
    means, floors = [], []
    for store, item in results[["store", "item"]].itertuples(index=False):
        _, test = holdout_split(select_series(data, int(store), int(item)), holdout)
        means.append(round(float(test["sales"].mean()), 2))
        floors.append(round(poisson_wape_floor(test["sales"].astype(float)), 2))
    out = results.copy()
    out["holdout_mean_sales"] = means
    out["poisson_wape_floor"] = floors
    out["prophet_wape_over_floor"] = (out["prophet_wape"] / out["poisson_wape_floor"]).round(2)
    return out


def series_scorecard(results: pd.DataFrame, store: int, item: int) -> dict[str, float]:
    """Return one series' ``wape``, ``mase`` and ``floor_ratio`` from saved backtest results.

    ``results`` is :func:`add_noise_floor` output. For the default model, read
    ``outputs/noise_floor_monthly_multiplicative.csv``. ``mase`` can be NaN (see :func:`backtest_all`).
    """
    columns = {"wape": "prophet_wape", "mase": "prophet_mase", "floor_ratio": "prophet_wape_over_floor"}
    missing = {"store", "item", *columns.values()} - set(results.columns)
    if missing:
        raise ValueError(f"results is missing columns: {sorted(missing)}")
    rows = results[(results["store"] == store) & (results["item"] == item)]
    if rows.empty:
        raise ValueError(f"no results for store={store}, item={item}")
    return {name: float(rows[column].iloc[0]) for name, column in columns.items()}


def holdout_split(df: pd.DataFrame, holdout: int = 90) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a dated series into (train, test), reserving the last ``holdout`` rows for testing."""
    ordered = df.sort_values("date").reset_index(drop=True)
    return ordered.iloc[:-holdout], ordered.iloc[-holdout:]


def _model_holdout(
    df: pd.DataFrame, holdout: int, forecaster: Forecaster | None
) -> tuple[pd.Series, pd.Series]:
    """Return (actual, predicted) for the last ``holdout`` days using ``forecaster``."""
    train, test = holdout_split(df, holdout)
    fit = forecaster or fit_forecast
    forecast = fit(train, holdout)
    predicted = forecast.tail(holdout)["yhat"].reset_index(drop=True)
    return test["sales"].reset_index(drop=True), predicted


def holdout_residuals(df: pd.DataFrame, holdout: int = 90, forecaster: Forecaster | None = None) -> pd.DataFrame:
    """Per-day holdout errors for one series, to look for patterns in what the model misses.

    Fits on all but the last ``holdout`` days (as in :func:`backtest_mape`) and returns one row per
    holdout day with ``date``, ``weekday`` (0 = Monday), ``actual``, ``yhat`` and
    ``residual`` (``actual - yhat``; positive means the model under-forecast).
    """
    _, test = holdout_split(df, holdout)
    actual, predicted = _model_holdout(df, holdout, forecaster)
    dates = pd.to_datetime(test["date"]).reset_index(drop=True)
    return pd.DataFrame(
        {
            "date": dates,
            "weekday": dates.dt.day_of_week,
            "actual": actual.astype(float),
            "yhat": predicted.astype(float),
            "residual": actual.astype(float) - predicted.astype(float),
        }
    )


def residual_profile(residuals: pd.DataFrame) -> dict[str, float]:
    """Summarise a :func:`holdout_residuals` table into numbers that separate bias from noise.

    Returns ``bias`` (mean residual), ``trend_per_30d`` (least-squares slope of the residual
    against day number, scaled to 30 days), ``weekday_spread`` (max minus min of the mean
    residual per weekday) and ``resid_std``. Pure noise gives all of the first three near 0.
    """
    if residuals.empty:
        raise ValueError("residuals is empty")
    r = residuals["residual"].astype(float)
    days = (residuals["date"] - residuals["date"].iloc[0]).dt.days.astype(float)
    centred = days - days.mean()
    denom = float((centred**2).sum())
    slope = float((centred * (r - r.mean())).sum()) / denom if denom else 0.0
    by_weekday = r.groupby(residuals["weekday"]).mean()
    return {
        "bias": float(r.mean()),
        "trend_per_30d": slope * 30,
        "weekday_spread": float(by_weekday.max() - by_weekday.min()),
        "resid_std": float(r.std(ddof=0)),
    }


def backtest_mape(df: pd.DataFrame, holdout: int = 90, forecaster: Forecaster | None = None) -> float:
    """Fit on all but the last ``holdout`` days and return the MAPE (%) on those days.

    ``forecaster`` defaults to :func:`fit_forecast` (Prophet); tests pass a cheap stand-in.
    """
    return mape(*_model_holdout(df, holdout, forecaster))


def seasonal_naive_forecast(history: pd.Series, periods: int, season: int = 7) -> pd.Series:
    """Baseline forecast: repeat the last ``season`` observed values for ``periods`` steps.

    With ``season=7`` on daily data this predicts "same as the same weekday last week",
    which is the standard baseline Prophet should beat to be worth its complexity.
    """
    if len(history) < season:
        raise ValueError(f"need at least {season} observations, got {len(history)}")
    last_season = history.iloc[-season:].to_numpy()
    values = [last_season[i % season] for i in range(periods)]
    return pd.Series(values, name="yhat", dtype=float)


def _baseline_holdout(df: pd.DataFrame, holdout: int, season: int) -> tuple[pd.Series, pd.Series]:
    """Return (actual, predicted) for the last ``holdout`` days using the seasonal-naive baseline."""
    train, test = holdout_split(df, holdout)
    predicted = seasonal_naive_forecast(train["sales"], periods=holdout, season=season)
    return test["sales"].reset_index(drop=True), predicted


def backtest_baseline_mape(df: pd.DataFrame, holdout: int = 90, season: int = 7) -> float:
    """Seasonal-naive counterpart of ``backtest_mape`` (no Prophet needed)."""
    return mape(*_baseline_holdout(df, holdout, season))


def _mase_or_nan(actual: pd.Series, predicted: pd.Series, history: pd.Series, season: int) -> float:
    """:func:`mase`, or NaN if undefined, so one flat series can't stop a run over hundreds."""
    try:
        return round(mase(actual, predicted, history, season), 3)
    except ValueError:
        return math.nan


def backtest_all(
    data: pd.DataFrame,
    holdout: int = 90,
    limit: int | None = None,
    forecaster: Forecaster | None = None,
    season: int = 7,
) -> pd.DataFrame:
    """Backtest the forecaster and the seasonal-naive baseline on every store-item series.

    Args:
        data: Long table with ``store``, ``item``, ``date`` and ``sales`` columns (``data/train.csv``).
        holdout: Days held out at the end of each series for scoring.
        limit: If set, only the first ``limit`` store-item pairs (sorted by store, then item).
        forecaster: Defaults to :func:`fit_forecast` (Prophet); tests pass a cheap stand-in.
        season: Season length for the seasonal-naive baseline.

    Returns:
        One row per series: ``store``, ``item``, ``prophet_mape``, ``seasonal_naive_mape``,
        ``prophet_wape``, ``seasonal_naive_wape``, ``prophet_mase``, ``seasonal_naive_mase`` and
        ``winner`` (decided on MAPE, as in ``outputs/baseline_comparison.csv``). The MASE columns
        are NaN where :func:`mase` is undefined, e.g. training sales that repeat exactly.
    """
    pairs = data[["store", "item"]].drop_duplicates().sort_values(["store", "item"])
    if limit is not None:
        pairs = pairs.head(limit)
    rows = []
    for store, item in pairs.itertuples(index=False):
        series = select_series(data, int(store), int(item))
        model_actual, model_pred = _model_holdout(series, holdout, forecaster)
        base_actual, base_pred = _baseline_holdout(series, holdout, season)
        history = holdout_split(series, holdout)[0]["sales"]
        model_mape = mape(model_actual, model_pred)
        baseline_mape = mape(base_actual, base_pred)
        rows.append(
            {
                "store": int(store),
                "item": int(item),
                "prophet_mape": round(model_mape, 2),
                "seasonal_naive_mape": round(baseline_mape, 2),
                "prophet_wape": round(wape(model_actual, model_pred), 2),
                "seasonal_naive_wape": round(wape(base_actual, base_pred), 2),
                "prophet_mase": _mase_or_nan(model_actual, model_pred, history, season),
                "seasonal_naive_mase": _mase_or_nan(base_actual, base_pred, history, season),
                "winner": "prophet" if model_mape < baseline_mape else "seasonal_naive",
            }
        )
    columns = [
        "store", "item", "prophet_mape", "seasonal_naive_mape", "prophet_wape", "seasonal_naive_wape",
        "prophet_mase", "seasonal_naive_mase", "winner",
    ]
    return pd.DataFrame(rows, columns=columns)


def plot_forecast(
    history: pd.DataFrame,
    forecast: pd.DataFrame,
    path: str | Path,
    title: str = "",
) -> Path:
    """Save a PNG of observed sales with the forecast and its interval band.

    Args:
        history: Observed series with ``date`` and ``sales`` columns.
        forecast: Frame with ``ds`` and ``yhat`` (and optionally ``yhat_lower``/``yhat_upper``),
            e.g. the output of :func:`fit_forecast`.
        path: Where to write the PNG; parent folders are created if needed.
        title: Optional chart title.

    Returns:
        The path the chart was written to.
    """
    import matplotlib

    matplotlib.use("Agg")  # headless: works in CI and scripts without a display
    import matplotlib.pyplot as plt

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(pd.to_datetime(history["date"]), history["sales"], lw=0.8, color="0.4", label="Observed")
    ds = pd.to_datetime(forecast["ds"])
    ax.plot(ds, forecast["yhat"], lw=1.2, color="tab:blue", label="Forecast")
    if {"yhat_lower", "yhat_upper"} <= set(forecast.columns):
        ax.fill_between(ds, forecast["yhat_lower"], forecast["yhat_upper"], color="tab:blue", alpha=0.2,
                        label="Uncertainty")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    if title:
        ax.set_title(title)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_components(model: Prophet, forecast: pd.DataFrame, path: str | Path) -> Path:
    """Save Prophet's trend / weekly / yearly components chart as a PNG.

    Args:
        model: A fitted ``prophet.Prophet`` (from ``fit_forecast(..., return_model=True)``).
        forecast: The forecast frame that model produced.
        path: Where to write the PNG; parent folders are created if needed.

    Returns:
        The path the chart was written to.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = model.plot_components(forecast)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_mape_distribution(results: pd.DataFrame, path: str | Path, bins: int = 30) -> Path:
    """Save overlaid histograms of per-series MAPE for Prophet vs the seasonal-naive baseline.

    Args:
        results: Output of :func:`backtest_all` (or ``outputs/backtest_mape.csv``), with
            ``prophet_mape`` and ``seasonal_naive_mape`` columns.
        path: Where to write the PNG; parent folders are created if needed.
        bins: Number of histogram bins, shared by both models so the bars line up.

    Returns:
        The path the chart was written to.
    """
    missing = {"prophet_mape", "seasonal_naive_mape"} - set(results.columns)
    if missing:
        raise ValueError(f"results is missing columns: {sorted(missing)}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    prophet = results["prophet_mape"].astype(float)
    naive = results["seasonal_naive_mape"].astype(float)
    lo = float(min(prophet.min(), naive.min()))
    hi = float(max(prophet.max(), naive.max()))
    edges = [lo + (hi - lo) * i / bins for i in range(bins + 1)] if hi > lo else bins

    fig, ax = plt.subplots(figsize=(8, 4))
    for values, label, color in (
        (prophet, "Prophet", "tab:blue"),
        (naive, "Seasonal naive", "tab:orange"),
    ):
        ax.hist(values, bins=edges, alpha=0.6, color=color, label=f"{label} (median {values.median():.1f}%)")
        ax.axvline(values.median(), color=color, lw=1.5, ls="--")
    ax.set_xlabel("MAPE on 90-day holdout (%)")
    ax.set_ylabel("Number of store-item series")
    ax.set_title(f"Backtest error across {len(results)} series (lower is better)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_wape_vs_floor(results: pd.DataFrame, path: str | Path) -> Path:
    """Scatter each series' WAPE against its mean daily sales, with the Poisson floor underneath.

    Args:
        results: Output of :func:`add_noise_floor` (``prophet_wape``, ``seasonal_naive_wape``,
            ``holdout_mean_sales`` and ``poisson_wape_floor`` columns).
        path: Where to write the PNG; parent folders are created if needed.

    Returns:
        The path the chart was written to.
    """
    needed = {"prophet_wape", "seasonal_naive_wape", "holdout_mean_sales", "poisson_wape_floor"}
    missing = needed - set(results.columns)
    if missing:
        raise ValueError(f"results is missing columns: {sorted(missing)}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered = results.sort_values("holdout_mean_sales")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(ordered["holdout_mean_sales"], ordered["seasonal_naive_wape"], s=10, alpha=0.5,
               color="tab:orange", label="Seasonal naive")
    ax.scatter(ordered["holdout_mean_sales"], ordered["prophet_wape"], s=10, alpha=0.6,
               color="tab:blue", label="Prophet")
    ax.plot(ordered["holdout_mean_sales"], ordered["poisson_wape_floor"], color="black", lw=1.5,
            label="Poisson noise floor")
    ax.set_xlabel("Mean daily sales in the 90-day holdout")
    ax.set_ylabel("WAPE on holdout (%)")
    ax.set_title(f"Forecast error vs volume across {len(results)} series")
    ax.set_ylim(bottom=0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
