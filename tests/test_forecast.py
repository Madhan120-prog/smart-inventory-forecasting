from pathlib import Path

import pandas as pd
import pytest

from forecast import mape, summarize_change, top_n_items


def test_top_n_items_orders_descending_and_limits():
    summary = pd.DataFrame({"item": [1, 2, 3, 4], "Forecasted Sales": [10.0, 40.0, 30.0, 20.0]})
    top = top_n_items(summary, n=2)
    assert list(top["item"]) == [2, 3]


def test_top_n_items_works_on_build_forecast_summary_output():
    from forecast import build_forecast_summary

    dates = pd.date_range("2020-01-01", periods=10)
    data = pd.concat(
        [pd.DataFrame({"store": 1, "item": i, "date": dates, "sales": 10.0 * i}) for i in (1, 2, 3)]
    )

    def repeat_mean(history: pd.DataFrame, periods: int) -> pd.DataFrame:
        return pd.DataFrame({"yhat": [history["sales"].mean()] * periods})

    summary = build_forecast_summary(data, store=1, items=[1, 2, 3], periods=5, forecaster=repeat_mean)
    assert list(top_n_items(summary, n=2)["Item ID"]) == [3, 2]


def test_series_scorecard_picks_the_matching_row():
    from forecast import series_scorecard

    results = pd.DataFrame(
        {
            "store": [1, 1, 2],
            "item": [1, 2, 1],
            "prophet_wape": [10.0, 20.0, 30.0],
            "prophet_mase": [0.7, 0.8, 0.9],
            "prophet_wape_over_floor": [1.0, 1.1, 1.2],
        }
    )
    assert series_scorecard(results, store=2, item=1) == {"wape": 30.0, "mase": 0.9, "floor_ratio": 1.2}
    with pytest.raises(ValueError, match="store=2, item=2"):
        series_scorecard(results, store=2, item=2)
    with pytest.raises(ValueError, match="prophet_mase"):
        series_scorecard(results.drop(columns="prophet_mase"), store=1, item=1)


def test_summarize_change():
    history = pd.DataFrame({"sales": [10.0] * 5})
    forecast = pd.DataFrame({"yhat": [15.0] * 5})
    assert summarize_change(history, forecast, window=5) == {
        "past_sales": 10.0,
        "forecasted_sales": 15.0,
        "change": 5.0,
    }


def test_fit_forecast_length_and_no_nans():
    pytest.importorskip("prophet")
    from forecast import fit_forecast

    dates = pd.date_range("2020-01-01", periods=60)
    df = pd.DataFrame({"date": dates, "sales": [10 + (i % 7) for i in range(60)]})
    out = fit_forecast(df, periods=10)
    assert len(out) == 70
    assert not out["yhat"].isna().any()


def test_fit_forecast_add_holidays_adds_holiday_effect():
    pytest.importorskip("prophet")
    from forecast import fit_forecast

    # Two years of daily data so Prophet sees each US holiday at least once.
    dates = pd.date_range("2020-01-01", periods=730)
    df = pd.DataFrame({"date": dates, "sales": [10 + (i % 7) for i in range(730)]})
    plain = fit_forecast(df, periods=10)
    with_holidays = fit_forecast(df, periods=10, add_holidays=True)
    assert "holidays" not in plain.columns
    assert "holidays" in with_holidays.columns
    assert "Christmas Day" in with_holidays.columns
    assert len(with_holidays) == len(plain) == 740


def test_month_dummies_one_hot_with_january_baseline():
    from forecast import month_dummies

    dates = pd.Series(pd.to_datetime(["2017-01-15", "2017-11-30", "2017-12-01"]), index=[7, 8, 9])
    out = month_dummies(dates)
    assert list(out.columns) == [f"month_{m}" for m in range(2, 13)]
    assert list(out.index) == [0, 1, 2]
    assert out.iloc[0].sum() == 0  # January: all zeros
    assert out.loc[1, "month_11"] == 1 and out.iloc[1].sum() == 1
    assert out.loc[2, "month_12"] == 1 and out.iloc[2].sum() == 1


def test_fit_forecast_monthly_steps_fits_a_month_boundary_jump():
    pytest.importorskip("prophet")
    from forecast import fit_forecast

    # Flat series that drops from 20 to 10 every 1 December and back up on 1 January.
    dates = pd.date_range("2015-01-01", "2017-12-31")
    sales = [10.0 if d.month == 12 else 20.0 for d in dates]
    df = pd.DataFrame({"date": dates, "sales": sales})
    out = fit_forecast(df, periods=0, monthly_steps=True)
    assert "month_12" in out.columns
    by_day = out.set_index("ds")["yhat"]
    # The step is sharp: the last day of November and the first day of December
    # are ~10 apart, which smooth yearly seasonality alone can't do.
    assert by_day["2017-11-30"] - by_day["2017-12-01"] == pytest.approx(10.0, abs=1.5)


def test_fit_forecast_rejects_unknown_seasonality_mode():
    from forecast import fit_forecast

    df = pd.DataFrame({"date": pd.date_range("2017-01-01", periods=10), "sales": 1.0})
    with pytest.raises(ValueError, match="seasonality_mode"):
        fit_forecast(df, seasonality_mode="geometric")  # type: ignore[call-overload]


@pytest.mark.parametrize("bad", [0, -3, "yes"])
def test_fit_forecast_rejects_bad_yearly_seasonality(bad):
    from forecast import fit_forecast

    df = pd.DataFrame({"date": pd.date_range("2017-01-01", periods=10), "sales": 1.0})
    with pytest.raises(ValueError, match="yearly_seasonality"):
        fit_forecast(df, yearly_seasonality=bad)


def test_fit_forecast_yearly_seasonality_off_or_low():
    pytest.importorskip("prophet")
    from forecast import fit_forecast

    dates = pd.date_range("2015-01-01", "2017-12-31")
    df = pd.DataFrame({"date": dates, "sales": [10.0 if d.month == 12 else 20.0 for d in dates]})
    model, out = fit_forecast(df, periods=0, return_model=True, monthly_steps=True, yearly_seasonality=False)
    assert "yearly" not in model.seasonalities
    assert "yearly" not in out.columns
    # Month steps alone still fit the December drop.
    by_day = out.set_index("ds")["yhat"]
    assert by_day["2017-11-30"] - by_day["2017-12-01"] == pytest.approx(10.0, abs=1.5)

    model, _ = fit_forecast(df, periods=0, return_model=True, yearly_seasonality=3)
    assert model.seasonalities["yearly"]["fourier_order"] == 3


def test_fit_forecast_multiplicative_month_steps_scale_with_level():
    pytest.importorskip("prophet")
    from forecast import fit_forecast

    # Level doubles from 20 to 40 over three years; December is always half the level.
    # An additive step is a fixed number of units, so it can't be right in both 2015
    # and 2017. A multiplicative step is a percentage, so it can.
    dates = pd.date_range("2015-01-01", "2017-12-31")
    level = [20.0 + 20.0 * i / (len(dates) - 1) for i in range(len(dates))]
    sales = [lv * (0.5 if d.month == 12 else 1.0) for d, lv in zip(dates, level)]
    df = pd.DataFrame({"date": dates, "sales": sales})
    out = fit_forecast(df, periods=0, monthly_steps=True, seasonality_mode="multiplicative")
    by_day = out.set_index("ds")["yhat"]
    for year in (2015, 2017):
        ratio = by_day[f"{year}-12-01"] / by_day[f"{year}-11-30"]
        assert ratio == pytest.approx(0.5, abs=0.05)


def test_mape_ignores_zero_actuals():
    actual = pd.Series([100.0, 0.0, 50.0])
    predicted = pd.Series([110.0, 5.0, 45.0])
    assert mape(actual, predicted) == pytest.approx(10.0)


def test_wape_hand_computed():
    from forecast import wape

    actual = pd.Series([100.0, 0.0, 50.0])
    predicted = pd.Series([110.0, 5.0, 45.0])
    # |errors| = 10 + 5 + 5 = 20; total actual = 150; 20 / 150 = 13.33%. The zero day still counts.
    assert wape(actual, predicted) == pytest.approx(40 / 3)


def test_wape_weights_by_volume_unlike_mape():
    from forecast import wape

    # One low-volume day with a big relative miss: MAPE is dominated by it, WAPE is not.
    actual = pd.Series([2.0, 100.0, 100.0])
    predicted = pd.Series([6.0, 100.0, 100.0])
    assert mape(actual, predicted) == pytest.approx(200 / 3)
    assert wape(actual, predicted) == pytest.approx(4 / 202 * 100)


def test_wape_all_zero_actuals_raises():
    from forecast import wape

    with pytest.raises(ValueError):
        wape(pd.Series([0.0, 0.0]), pd.Series([1.0, 2.0]))


def test_holdout_split_keeps_last_rows_for_test():
    from forecast import holdout_split

    df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=10)[::-1], "sales": range(10)})
    train, test = holdout_split(df, holdout=3)
    assert len(train) == 7 and len(test) == 3
    assert train["date"].max() < test["date"].min()


def test_seasonal_naive_repeats_last_season():
    from forecast import seasonal_naive_forecast

    history = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    out = seasonal_naive_forecast(history, periods=5, season=3)
    assert list(out) == [3.0, 4.0, 5.0, 3.0, 4.0]


def test_seasonal_naive_rejects_short_history():
    from forecast import seasonal_naive_forecast

    with pytest.raises(ValueError):
        seasonal_naive_forecast(pd.Series([1.0, 2.0]), periods=3, season=7)


def test_backtest_baseline_mape_is_zero_on_perfectly_weekly_series():
    from forecast import backtest_baseline_mape

    dates = pd.date_range("2020-01-01", periods=42)
    df = pd.DataFrame({"date": dates, "sales": [10.0 + (i % 7) for i in range(42)]})
    assert backtest_baseline_mape(df, holdout=14, season=7) == pytest.approx(0.0)


def _store_data() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=10)
    frames = [
        pd.DataFrame({"date": dates, "store": 1, "item": item, "sales": float(item * 10)})
        for item in (1, 2, 3)
    ]
    frames.append(pd.DataFrame({"date": dates, "store": 2, "item": 1, "sales": 999.0}))
    return pd.concat(frames, ignore_index=True).sample(frac=1, random_state=0)


def test_select_series_filters_and_sorts():
    from forecast import select_series

    out = select_series(_store_data(), store=1, item=2)
    assert list(out.columns) == ["date", "sales"]
    assert len(out) == 10 and (out["sales"] == 20.0).all()
    assert out["date"].is_monotonic_increasing


def test_select_series_rejects_unknown_pair():
    from forecast import select_series

    with pytest.raises(ValueError):
        select_series(_store_data(), store=3, item=1)


def test_select_product_sums_regions_per_day():
    from forecast import select_product

    data = pd.DataFrame(
        {
            "Date": ["2024-07-02", "2024-07-01", "2024-07-01", "2024-07-01"],
            "Product": ["Brake Pads", "Brake Pads", "Brake Pads", "Oil Filter"],
            "Region": ["East", "East", "West", "East"],
            "Units_Sold": [5, 10, 20, 99],
        }
    )
    out = select_product(data, "Brake Pads")
    assert out.to_dict("list") == {"date": ["2024-07-01", "2024-07-02"], "sales": [30, 5]}
    with pytest.raises(ValueError, match="Wiper"):
        select_product(data, "Wiper")


def test_build_forecast_summary_with_stub_forecaster():
    from forecast import build_forecast_summary

    def grow_by_item(history: pd.DataFrame, periods: int) -> pd.DataFrame:
        # Pretend each item's demand rises by its own base level / 10.
        base = history["sales"].iloc[0]
        return pd.DataFrame({"yhat": [base + base / 10] * periods})

    summary = build_forecast_summary(_store_data(), store=1, items=[1, 2, 3], periods=5, forecaster=grow_by_item)
    assert list(summary.columns) == ["Item ID", "Past Sales", "Forecasted Sales", "Change"]
    assert list(summary["Item ID"]) == [3, 2, 1]  # sorted by Change, largest first
    assert summary.loc[0].to_dict() == {"Item ID": 3, "Past Sales": 30.0, "Forecasted Sales": 33.0, "Change": 3.0}


def test_build_forecast_summary_defaults_to_fit_monthly_forecast(monkeypatch):
    """Without a forecaster argument, the summary uses the monthly-steps model (no Prophet needed)."""
    import forecast

    calls = []

    def fake_monthly(history: pd.DataFrame, periods: int) -> pd.DataFrame:
        calls.append(periods)
        return pd.DataFrame({"yhat": [history["sales"].iloc[-1]] * periods})

    monkeypatch.setattr(forecast, "fit_monthly_forecast", fake_monthly)
    summary = forecast.build_forecast_summary(_store_data(), store=1, items=[1, 2], periods=5)
    assert calls == [5, 5]
    assert len(summary) == 2


def test_fit_monthly_forecast_adds_multiplicative_month_steps():
    pytest.importorskip("prophet")
    from forecast import fit_monthly_forecast

    dates = pd.date_range("2016-01-01", "2017-12-31", freq="D")
    df = pd.DataFrame({"date": dates, "sales": [10.0 if d.month == 12 else 20.0 for d in dates]})
    out = fit_monthly_forecast(df, periods=0)
    assert "month_12" in out.columns
    assert "multiplicative_terms" in out.columns
    december = out[out["ds"].dt.month == 12]["yhat"].mean()
    november = out[out["ds"].dt.month == 11]["yhat"].mean()
    assert december / november == pytest.approx(0.5, abs=0.1)


def test_build_forecast_summary_with_prophet_matches_committed_output():
    """End-to-end smoke test: the notebook's real Prophet path (monthly steps) on store 1, item 1.

    Re-derives one row of outputs/store1_top5_forecast_summary.csv from data/train.csv,
    so a change to forecast.py or the pinned Prophet version that shifts results is caught.
    """
    pytest.importorskip("prophet")
    from pathlib import Path

    from forecast import build_forecast_summary

    root = Path(__file__).resolve().parent.parent
    train = pd.read_csv(root / "data" / "train.csv", parse_dates=["date"])
    expected = pd.read_csv(root / "outputs" / "store1_top5_forecast_summary.csv").set_index("Item ID").loc[1]

    summary = build_forecast_summary(train, store=1, items=[1], periods=90)

    assert list(summary.columns) == ["Item ID", "Past Sales", "Forecasted Sales", "Change"]
    row = summary.loc[0]
    assert row["Item ID"] == 1
    assert row["Past Sales"] == pytest.approx(expected["Past Sales"], abs=0.01)
    assert row["Forecasted Sales"] == pytest.approx(expected["Forecasted Sales"], abs=0.05)
    assert row["Change"] == pytest.approx(expected["Change"], abs=0.05)


def test_plot_forecast_writes_png(tmp_path):
    pytest.importorskip("matplotlib")
    from forecast import plot_forecast

    dates = pd.date_range("2020-01-01", periods=30)
    history = pd.DataFrame({"date": dates[:20], "sales": [10.0 + i % 7 for i in range(20)]})
    forecast = pd.DataFrame(
        {"ds": dates, "yhat": [12.0] * 30, "yhat_lower": [10.0] * 30, "yhat_upper": [14.0] * 30}
    )
    out = plot_forecast(history, forecast, tmp_path / "charts" / "item.png", title="test")
    assert out.exists()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_components_writes_png(tmp_path):
    pytest.importorskip("prophet")
    from forecast import fit_forecast, plot_components

    dates = pd.date_range("2020-01-01", periods=400)
    history = pd.DataFrame({"date": dates, "sales": [20.0 + (i % 7) + i * 0.01 for i in range(400)]})
    model, forecast = fit_forecast(history, periods=14, return_model=True)
    assert len(forecast) == 414
    out = plot_components(model, forecast, tmp_path / "components.png")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_mase_hand_computed():
    from forecast import mase

    # Season 1 on a +1/day history gives a scale of 1; the errors are 1 and 2, so MASE is 1.5.
    history = pd.Series([1, 2, 3, 4, 5, 6, 7, 8])
    assert mase(pd.Series([10, 10]), pd.Series([9, 12]), history, season=1) == pytest.approx(1.5)
    # Season 2 doubles the scale. A holdout-style index must not change the result.
    history.index = range(100, 108)
    assert mase(pd.Series([10, 10]), pd.Series([9, 12]), history, season=2) == pytest.approx(0.75)


def test_mase_perfect_forecast_is_zero():
    from forecast import mase

    actual = pd.Series([3.0, 4.0])
    assert mase(actual, actual, pd.Series([1, 2, 4, 8]), season=1) == 0.0


@pytest.mark.parametrize(
    ("history", "season", "message"),
    [([5, 5, 5, 5], 1, "undefined"), ([1, 2, 3], 3, "more than 3"), ([1, 2, 3], 0, "at least 1")],
)
def test_mase_rejects_unusable_history(history, season, message):
    from forecast import mase

    with pytest.raises(ValueError, match=message):
        mase(pd.Series([1.0]), pd.Series([1.0]), pd.Series(history), season=season)


def test_backtest_all_with_stub_forecaster():
    from forecast import backtest_all

    # Two stores x two items, 28 days each, with a clean weekly pattern scaled per series.
    weekly = [10, 12, 14, 16, 18, 20, 22]
    rows = []
    for store in (1, 2):
        for item in (1, 2):
            scale = store * item
            for day, date in enumerate(pd.date_range("2024-01-01", periods=28)):
                rows.append({"date": date, "store": store, "item": item, "sales": weekly[day % 7] * scale})
    data = pd.DataFrame(rows)

    def flat_mean(history: pd.DataFrame, periods: int) -> pd.DataFrame:
        # Stand-in "model": history (for in-sample rows) followed by the mean, repeated.
        future = [history["sales"].mean()] * periods
        return pd.DataFrame({"yhat": list(history["sales"]) + future})

    result = backtest_all(data, holdout=7, forecaster=flat_mean)
    assert list(result.columns) == [
        "store", "item", "prophet_mape", "seasonal_naive_mape", "prophet_wape", "seasonal_naive_wape",
        "prophet_mase", "seasonal_naive_mase", "winner",
    ]
    assert list(zip(result["store"], result["item"])) == [(1, 1), (1, 2), (2, 1), (2, 2)]
    # Seasonal naive is exact on a perfectly weekly series, so it beats the flat mean everywhere.
    assert (result["seasonal_naive_mape"] == 0).all()
    assert (result["prophet_mape"] > 0).all()
    assert (result["winner"] == "seasonal_naive").all()
    # WAPE is scale-free: flat mean misses by 24/112 of volume on every series, whatever the scale.
    assert (result["seasonal_naive_wape"] == 0).all()
    assert result["prophet_wape"].tolist() == [21.43] * 4

    limited = backtest_all(data, holdout=7, limit=2, forecaster=flat_mean)
    assert len(limited) == 2

    # Training sales repeat exactly every week, so MASE has no scale: NaN, not a crash.
    assert result[["prophet_mase", "seasonal_naive_mase"]].isna().all().all()

    # Add 1 x scale per week: the weekly step is the MASE scale, and seasonal naive misses by one step.
    data["sales"] += [(day // 7) * store * item for store in (1, 2) for item in (1, 2) for day in range(28)]
    growing = backtest_all(data, holdout=7, forecaster=flat_mean)
    assert growing["seasonal_naive_mase"].tolist() == [1.0] * 4
    # Flat mean is 17 against actuals 13..25: errors 4, 2, 0, 2, 4, 6, 8 average 26/7.
    assert growing["prophet_mase"].tolist() == [3.714] * 4


def test_plot_mape_distribution_writes_png(tmp_path):
    pytest.importorskip("matplotlib")
    from forecast import plot_mape_distribution

    results = pd.DataFrame({"prophet_mape": [10.0, 12.5, 20.0], "seasonal_naive_mape": [22.0, 25.0, 40.0]})
    out = plot_mape_distribution(results, tmp_path / "charts" / "mape.png")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_mape_distribution_rejects_missing_columns(tmp_path):
    from forecast import plot_mape_distribution

    with pytest.raises(ValueError, match="seasonal_naive_mape"):
        plot_mape_distribution(pd.DataFrame({"prophet_mape": [1.0]}), tmp_path / "x.png")


def test_poisson_mad_matches_known_values():
    import math

    from forecast import poisson_mad

    assert poisson_mad(0) == 0.0
    # lam = 1: E|Y - 1| = P(Y=0)*1 + sum_{y>=2}(y-1)P(y) = 2/e
    assert poisson_mad(1.0) == pytest.approx(2 / math.e)
    # Large lam approaches the normal approximation sqrt(2*lam/pi).
    assert poisson_mad(400.0) == pytest.approx(math.sqrt(2 * 400 / math.pi), rel=1e-3)
    with pytest.raises(ValueError):
        poisson_mad(-1.0)


def test_poisson_mad_agrees_with_direct_sum():
    import math

    from forecast import poisson_mad

    lam = 7.3
    direct = sum(abs(y - lam) * math.exp(-lam) * lam**y / math.factorial(y) for y in range(80))
    assert poisson_mad(lam) == pytest.approx(direct)


def test_poisson_wape_floor_shrinks_with_volume():
    from forecast import poisson_wape_floor

    low = poisson_wape_floor(pd.Series([15.0] * 30))
    high = poisson_wape_floor(pd.Series([60.0] * 30))
    assert low > high > 0
    # Four times the volume -> about half the relative noise.
    assert low / high == pytest.approx(2, rel=0.05)
    with pytest.raises(ValueError):
        poisson_wape_floor(pd.Series([0.0, 0.0]))


def test_add_noise_floor_adds_columns(tmp_path):
    from forecast import add_noise_floor

    dates = pd.date_range("2024-01-01", periods=14)
    data = pd.concat(
        [
            pd.DataFrame({"date": dates, "store": 1, "item": 1, "sales": 10.0}),
            pd.DataFrame({"date": dates, "store": 1, "item": 2, "sales": 40.0}),
        ]
    )
    results = pd.DataFrame({"store": [1, 1], "item": [1, 2], "prophet_wape": [30.0, 15.0]})
    out = add_noise_floor(results, data, holdout=7)
    assert out["holdout_mean_sales"].tolist() == [10.0, 40.0]
    assert out["poisson_wape_floor"].iloc[0] > out["poisson_wape_floor"].iloc[1]
    expected_ratio = round(30.0 / out["poisson_wape_floor"].iloc[0], 2)
    assert out["prophet_wape_over_floor"].iloc[0] == pytest.approx(expected_ratio, abs=0.01)
    assert "holdout_mean_sales" not in results.columns  # input left untouched

    with pytest.raises(ValueError, match="prophet_wape"):
        add_noise_floor(results.drop(columns="prophet_wape"), data)


def test_plot_wape_vs_floor_writes_png(tmp_path):
    pytest.importorskip("matplotlib")
    from forecast import plot_wape_vs_floor

    results = pd.DataFrame(
        {
            "prophet_wape": [18.0, 10.0],
            "seasonal_naive_wape": [30.0, 20.0],
            "holdout_mean_sales": [15.0, 60.0],
            "poisson_wape_floor": [20.5, 10.3],
        }
    )
    out = plot_wape_vs_floor(results, tmp_path / "floor.png")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_holdout_residuals_and_profile_with_stub_forecaster():
    from forecast import holdout_residuals, residual_profile

    # 8 weeks, Monday start: weekly pattern plus a steady upward trend of 0.5 sales/day.
    dates = pd.date_range("2024-01-01", periods=56)
    weekly = [10, 12, 14, 16, 18, 20, 22]
    df = pd.DataFrame({"date": dates, "sales": [weekly[i % 7] + 0.5 * i for i in range(56)]})

    def last_week_repeated(history: pd.DataFrame, periods: int) -> pd.DataFrame:
        # Seasonal naive as a "model": captures the weekday shape but not the trend.
        last = list(history["sales"].iloc[-7:])
        return pd.DataFrame({"yhat": list(history["sales"]) + [last[i % 7] for i in range(periods)]})

    res = holdout_residuals(df, holdout=14, forecaster=last_week_repeated)
    assert list(res.columns) == ["date", "weekday", "actual", "yhat", "residual"]
    assert len(res) == 14
    assert res["date"].iloc[0] == pd.Timestamp("2024-02-12") and res["weekday"].iloc[0] == 0
    # Week 1 of the holdout is 7 days ahead of the copied week (+3.5), week 2 is 14 days ahead (+7.0).
    assert list(res["residual"]) == pytest.approx([3.5] * 7 + [7.0] * 7)

    profile = residual_profile(res)
    assert profile["bias"] == pytest.approx(5.25)  # under-forecast on average
    assert profile["trend_per_30d"] > 0  # misses grow over time: a missed trend, not noise
    assert profile["weekday_spread"] == pytest.approx(0.0)  # the weekday shape itself is right


def test_residual_profile_rejects_empty():
    from forecast import residual_profile

    with pytest.raises(ValueError):
        residual_profile(pd.DataFrame(columns=["date", "weekday", "residual"]))


def test_brake_pads_forecast_file_matches_summary():
    # The saved file once held the Air Filter forecast because notebook cells were run out of order.
    outputs = Path(__file__).resolve().parent.parent / "outputs"
    forecast = pd.read_csv(outputs / "Brake Pads_forecast.csv")
    summary = pd.read_csv(outputs / "product_demand_summary.csv").set_index("Product")
    assert forecast["yhat"].tail(30).mean() == pytest.approx(summary.loc["Brake Pads", "Forecasted_Sales"], abs=0.01)
