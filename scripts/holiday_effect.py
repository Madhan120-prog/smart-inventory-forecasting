"""Does adding US holidays, or month-of-year steps, remove the shared calendar miss found by scripts/residuals.py?

Refits the same random sample of series as residuals.py (``random_state=0``) four times: plain,
``add_holidays=True``, ``monthly_steps=True`` and ``monthly_steps=True`` with
``seasonality_mode="multiplicative"``, and compares:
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
        "wape_plain", "wape_holidays", "wape_monthly", "wape_monthly_mult",
        "delta", "delta_monthly", "delta_monthly_mult",
    ]
    print(wapes[cols].median().round(2).to_string())
    print(f"holidays better on {(wapes['delta'] < 0).sum()}/{len(wapes)} series")
    print(f"monthly steps better on {(wapes['delta_monthly'] < 0).sum()}/{len(wapes)} series")
    mult_vs_add = (wapes["wape_monthly_mult"] < wapes["wape_monthly"]).sum()
    print(f"multiplicative monthly steps better than additive on {mult_vs_add}/{len(wapes)} series")


if __name__ == "__main__":
    main()
