"""Check the series where multiplicative monthly steps made Prophet's WAPE worse: pattern or noise?

Reads outputs/noise_floor.csv (plain Prophet) and outputs/noise_floor_monthly_multiplicative.csv, so
Prophet is not needed. Writes outputs/monthly_steps_losers.csv (the worse series, largest loss first)
and prints how they split by volume quintile, store and item.
Usage (from the repo root):  python scripts/monthly_losers.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def main() -> None:
    plain = pd.read_csv(OUT / "noise_floor.csv")
    monthly = pd.read_csv(OUT / "noise_floor_monthly_multiplicative.csv")
    d = plain.merge(monthly, on=["store", "item"], suffixes=("_plain", "_monthly"))
    d["volume"] = d["holdout_mean_sales_plain"]
    d["wape_change"] = d["prophet_wape_monthly"] - d["prophet_wape_plain"]
    worse = d[d["wape_change"] > 0].sort_values("wape_change", ascending=False)
    better = d[d["wape_change"] <= 0]

    cols = ["store", "item", "volume", "prophet_wape_plain", "prophet_wape_monthly", "wape_change",
            "poisson_wape_floor_monthly", "prophet_wape_over_floor_monthly"]
    csv = OUT / "monthly_steps_losers.csv"
    worse[cols].to_csv(csv, index=False)
    print(f"wrote {csv.relative_to(ROOT)}")

    print(f"worse on {len(worse)}/{len(d)} series; median loss +{worse['wape_change'].median():.2f} WAPE pts "
          f"(max +{worse['wape_change'].max():.2f}); median gain on the rest {better['wape_change'].median():.2f}")
    print(f"median volume: worse {worse['volume'].median():.1f}, better {better['volume'].median():.1f} sales/day")
    d["volume_quintile"] = pd.qcut(d["volume"], 5, labels=False) + 1
    by_q = d.groupby("volume_quintile").agg(
        series=("wape_change", "size"),
        worse=("wape_change", lambda s: int((s > 0).sum())),
        median_change=("wape_change", "median"),
        median_volume=("volume", "median"),
    )
    print(by_q.round(2).to_string())
    print("worse per store:", worse["store"].value_counts().sort_index().to_dict())
    print("most-repeated items:", worse["item"].value_counts().head(5).to_dict())


if __name__ == "__main__":
    main()
