"""Look for patterns in Prophet's holdout misses on the series furthest above the noise floor.

Reads outputs/noise_floor.csv (from scripts/noise_floor.py) and data/train.csv, refits Prophet on
the top-N series by ``prophet_wape_over_floor`` and on the N series closest to the floor (for
comparison), and writes outputs/residual_profile.csv and outputs/residuals_worst.png.
It then refits a random sample of series and writes the weekly cross-series mean residual (as % of
each series' holdout mean) to outputs/residual_weekly_common.csv, to test for a shared calendar effect.
Needs Prophet. Usage (from the repo root):  python scripts/residuals.py [--n 5] [--sample 50]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forecast import holdout_residuals, residual_profile, select_series  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--sample", type=int, default=50)
    args = parser.parse_args()
    n = args.n

    floor = pd.read_csv(ROOT / "outputs" / "noise_floor.csv")
    data = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["date"])
    groups = {
        "worst": floor.nlargest(n, "prophet_wape_over_floor"),
        "at_floor": floor.nsmallest(n, "prophet_wape_over_floor"),
    }

    rows, worst_residuals = [], {}
    for group, chosen in groups.items():
        for store, item, mean_sales, ratio in zip(
            chosen["store"].astype(int),
            chosen["item"].astype(int),
            chosen["holdout_mean_sales"],
            chosen["prophet_wape_over_floor"],
        ):
            series = select_series(data, store, item)
            res = holdout_residuals(series)
            profile = residual_profile(res)
            rows.append(
                {
                    "group": group,
                    "store": store,
                    "item": item,
                    "holdout_mean_sales": mean_sales,
                    "prophet_wape_over_floor": ratio,
                    **{k: round(v, 2) for k, v in profile.items()},
                }
            )
            if group == "worst":
                worst_residuals[f"store {store} / item {item}"] = res

    out = pd.DataFrame(rows)
    csv = ROOT / "outputs" / "residual_profile.csv"
    out.to_csv(csv, index=False)

    fig, (by_date, by_day) = plt.subplots(1, 2, figsize=(12, 4))
    for label, res in worst_residuals.items():
        by_date.plot(res["date"], res["residual"].rolling(7, center=True).mean(), label=label)
        by_day.plot(res.groupby("weekday")["residual"].mean(), marker="o", label=label)
    by_date.axhline(0, color="grey", lw=0.8)
    by_date.set_title("Holdout residual (actual − yhat), 7-day mean")
    by_day.axhline(0, color="grey", lw=0.8)
    by_day.set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    by_day.set_title("Mean holdout residual by weekday")
    by_day.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    png = ROOT / "outputs" / "residuals_worst.png"
    fig.savefig(png, dpi=120)
    print(f"wrote {csv.relative_to(ROOT)} and {png.relative_to(ROOT)}")
    print(out.to_string(index=False))
    print(out.groupby("group")[["bias", "trend_per_30d", "weekday_spread", "resid_std"]].median().round(2))

    # Shared calendar effect: do different series miss on the same dates?
    sample = floor.sample(args.sample, random_state=0)
    pct = []
    for store, item, mean_sales in zip(
        sample["store"].astype(int), sample["item"].astype(int), sample["holdout_mean_sales"]
    ):
        resid = holdout_residuals(select_series(data, store, item)).set_index("date")["residual"]
        pct.append(resid / mean_sales * 100)
    table = pd.concat(pct, axis=1)
    common = table.mean(axis=1)
    weekly = common.resample("W").mean().round(2).rename("mean_residual_pct")
    se = float(table.std().median()) / (args.sample * 7) ** 0.5
    weekly_csv = ROOT / "outputs" / "residual_weekly_common.csv"
    weekly.to_frame().assign(z=(weekly / se).round(1)).to_csv(weekly_csv)
    shared = float(common.var() / table.var().mean())
    print(f"wrote {weekly_csv.relative_to(ROOT)}; noise SE of a weekly value: {se:.2f}%")
    print(f"share of residual variance common to all {args.sample} series: {shared:.2f}")
    print(weekly.to_string())


if __name__ == "__main__":
    main()
