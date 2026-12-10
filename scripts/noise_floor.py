"""Compare Prophet's backtest WAPE with the Poisson noise floor for every series.

Reads outputs/backtest_mape.csv (from scripts/backtest_all.py) and data/train.csv, so Prophet
is not needed. Writes outputs/noise_floor.csv and outputs/wape_vs_noise_floor.png.
Usage (from the repo root):  python scripts/noise_floor.py [--input outputs/backtest_mape.csv]

With a different --input (e.g. outputs/backtest_mape_monthly_multiplicative.csv) the outputs get the
same suffix (outputs/noise_floor_monthly_multiplicative.csv, ...) so the default files stay untouched.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forecast import add_noise_floor, plot_wape_vs_floor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "outputs" / "backtest_mape.csv")
    args = parser.parse_args()
    suffix = args.input.stem.removeprefix("backtest_mape")

    results = pd.read_csv(args.input)
    data = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["date"])
    floored = add_noise_floor(results, data)
    csv = ROOT / "outputs" / f"noise_floor{suffix}.csv"
    floored.to_csv(csv, index=False)
    png = plot_wape_vs_floor(floored, ROOT / "outputs" / f"wape_vs_noise_floor{suffix}.png")
    print(f"wrote {csv.relative_to(ROOT)} and {png.relative_to(ROOT)}")

    ratio = floored["prophet_wape_over_floor"]
    print(f"Prophet WAPE / floor: median {ratio.median():.2f}, min {ratio.min():.2f}, max {ratio.max():.2f}")
    low = floored.nsmallest(20, "holdout_mean_sales")
    high = floored.nlargest(20, "holdout_mean_sales")
    for name, group in (("20 lowest-volume", low), ("20 highest-volume", high)):
        print(
            f"{name}: mean sales {group['holdout_mean_sales'].median():.1f}, "
            f"Prophet WAPE {group['prophet_wape'].median():.1f}%, "
            f"floor {group['poisson_wape_floor'].median():.1f}%, "
            f"ratio {group['prophet_wape_over_floor'].median():.2f}"
        )


if __name__ == "__main__":
    main()
