"""Does adding US holidays, or month-of-year steps, remove the shared calendar miss found by scripts/residuals.py?

Refits the same random sample of series as residuals.py (``random_state=0``) six times: plain,
``add_holidays=True``, ``monthly_steps=True``, ``monthly_steps=True`` with
``seasonality_mode="multiplicative"`` (``monthly_mult``, the default path), and ``monthly_mult`` with the
yearly Fourier curve off (``yearly_off``) or reduced to 3 terms (``yearly_low``), and compares:
  * holdout WAPE per series (``outputs/holiday_wape.csv``),
  * the weekly cross-series mean residual as % of sales (``outputs/holiday_weekly_common.csv``).
Needs Prophet. Usage (from the repo root):  python scripts/holiday_effect.py [--sample 50]
"""
from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forecast import Forecaster, fit_forecast, holdout_residuals, select_series, wape  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=50)
    args = parser.parse_args()

    floor = pd.read_csv(ROOT / "outputs" / "noise_floor.csv")
    data = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["date"])
    sample = floor.sample(args.sample, random_state=0)
    variants: dict[str, Forecaster] = {
        "plain": fit_forecast,
        "holidays": partial(fit_forecast, add_holidays=True),
        "monthly": partial(fit_forecast, monthly_steps=True),
        "monthly_mult": partial(fit_forecast, monthly_steps=True, seasonality_mode="multiplicative"),
        "yearly_off": partial(
            fit_forecast, monthly_steps=True, seasonality_mode="multiplicative", yearly_seasonality=False
        ),
        "yearly_low": partial(
            fit_forecast, monthly_steps=True, seasonality_mode="multiplicative", yearly_seasonality=3
        ),
    }

    wape_rows = []
    pct: dict[str, list[pd.Series]] = {name: [] for name in variants}
    for store, item, mean_sales in zip(
        sample["store"].astype(int), sample["item"].astype(int), sample["holdout_mean_sales"]
    ):
        series = select_series(data, store, item)
        row: dict[str, float] = {"store": store, "item": item}
        for name, forecaster in variants.items():
            res = holdout_residuals(series, forecaster=forecaster)
            row[f"wape_{name}"] = round(wape(res["actual"], res["yhat"]), 2)
            pct[name].append(res.set_index("date")["residual"] / mean_sales * 100)
        wape_rows.append(row)

    wapes = pd.DataFrame(wape_rows)
    wapes["delta"] = (wapes["wape_holidays"] - wapes["wape_plain"]).round(2)
    wapes["delta_monthly"] = (wapes["wape_monthly"] - wapes["wape_plain"]).round(2)
    wapes["delta_monthly_mult"] = (wapes["wape_monthly_mult"] - wapes["wape_plain"]).round(2)
    wapes["delta_yearly_off"] = (wapes["wape_yearly_off"] - wapes["wape_monthly_mult"]).round(2)
    wapes["delta_yearly_low"] = (wapes["wape_yearly_low"] - wapes["wape_monthly_mult"]).round(2)
    wapes.to_csv(ROOT / "outputs" / "holiday_wape.csv", index=False)

    weekly = {}
    for name, parts in pct.items():
        table = pd.concat(parts, axis=1)
        common = table.mean(axis=1)
        weekly[name] = common.resample("W").mean().round(2)
        shared = float(common.var() / table.var().mean())
        print(f"{name}: share of residual variance common to all series = {shared:.3f}")
    weekly_df = pd.DataFrame(weekly)
    weekly_df.to_csv(ROOT / "outputs" / "holiday_weekly_common.csv")

    print(weekly_df.to_string())
    cols = [
        "wape_plain", "wape_holidays", "wape_monthly", "wape_monthly_mult", "wape_yearly_off", "wape_yearly_low",
        "delta", "delta_monthly", "delta_monthly_mult", "delta_yearly_off", "delta_yearly_low",
    ]
    print(wapes[cols].median().round(2).to_string())
    print(f"holidays better on {(wapes['delta'] < 0).sum()}/{len(wapes)} series")
    print(f"monthly steps better on {(wapes['delta_monthly'] < 0).sum()}/{len(wapes)} series")
    mult_vs_add = (wapes["wape_monthly_mult"] < wapes["wape_monthly"]).sum()
    print(f"multiplicative monthly steps better than additive on {mult_vs_add}/{len(wapes)} series")
    for name in ("yearly_off", "yearly_low"):
        better = (wapes[f"delta_{name}"] < 0).sum()
        print(f"{name} better than monthly_mult on {better}/{len(wapes)} series")


if __name__ == "__main__":
    main()
