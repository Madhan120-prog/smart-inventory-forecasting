"""Render the Prophet vs seasonal-naive MAPE histogram for the README.

Reads outputs/backtest_mape.csv (written by scripts/backtest_all.py), so Prophet is not needed.
Usage (from the repo root):  python scripts/plot_mape.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forecast import plot_mape_distribution  # noqa: E402


def main() -> None:
    results = pd.read_csv(ROOT / "outputs" / "backtest_mape.csv")
    out = plot_mape_distribution(results, ROOT / "outputs" / "backtest_mape_distribution.png")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
