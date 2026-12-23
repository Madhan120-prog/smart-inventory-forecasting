"""Backtest Prophet against the seasonal-naive baseline on every store/item series.

Usage:
    python scripts/backtest_all.py [--holdout 90] [--limit N] [--monthly {additive,multiplicative}]
                                   [--yearly off]

Writes outputs/backtest_mape.csv (one row per series: MAPE, WAPE and MASE) and prints a win count.
With --monthly, Prophet gets month-of-year step regressors (``fit_forecast(monthly_steps=True)``)
in the given seasonality mode, and the result goes to outputs/backtest_mape_monthly_<mode>.csv
so the plain-Prophet results stay untouched. With --monthly and --yearly off, Prophet's smooth
yearly Fourier curve is also turned off (``yearly_seasonality=False``) and the file name gets a
``_yearly_off`` suffix.
"""
from __future__ import annotations

import argparse
import logging
import sys
from functools import partial
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forecast import Forecaster, backtest_all, fit_forecast  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", type=int, default=90)
    parser.add_argument("--limit", type=int, default=None, help="only the first N store-item pairs")
    parser.add_argument(
        "--monthly",
        choices=["additive", "multiplicative"],
        default=None,
        help="add month-of-year step regressors to Prophet in this seasonality mode",
    )
    parser.add_argument(
        "--yearly",
        choices=["auto", "off"],
        default="auto",
        help="with --monthly: 'off' turns off Prophet's yearly Fourier curve",
    )
    args = parser.parse_args()
    if args.yearly == "off" and not args.monthly:
        parser.error("--yearly off needs --monthly (the month steps carry the yearly shape)")

    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)

    data = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["date"])
    forecaster: Forecaster | None = None
    out = ROOT / "outputs" / "backtest_mape.csv"
    if args.monthly:
        yearly_off = args.yearly == "off"
        forecaster = partial(
            fit_forecast,
            monthly_steps=True,
            seasonality_mode=args.monthly,
            yearly_seasonality=False if yearly_off else "auto",
        )
        suffix = "_yearly_off" if yearly_off else ""
        out = ROOT / "outputs" / f"backtest_mape_monthly_{args.monthly}{suffix}.csv"
    result = backtest_all(data, holdout=args.holdout, limit=args.limit, forecaster=forecaster)

    result.to_csv(out, index=False)
    wins = int((result["winner"] == "prophet").sum())
    print(f"wrote {out.relative_to(ROOT)}")
    print(f"Prophet beats seasonal naive on {wins} of {len(result)} series")
    metrics = [f"{model}_{m}" for m in ("mape", "wape", "mase") for model in ("prophet", "seasonal_naive")]
    print(result[metrics].describe().round(2).to_string())


if __name__ == "__main__":
    main()
