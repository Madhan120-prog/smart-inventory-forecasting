# Smart Inventory Forecasting: Task List

_Last updated by the weekly review routine: 2026-12-31._

This file replaces the separate weekly-plan branches (`weekly-plan-2026-10-20`,
`weekly/forecasting-next-steps`, `weekly/next-steps`, `claude/weekly-python-review`,
`claude/weekly-roadmap`). Each of those added only a planning note, and none were merged,
so they can be deleted. Track everything here on `feat/forecast-module`.

## Done (on this branch)
- [x] `forecast.py` module pulled out of the notebook: `fit_forecast`, `summarize_change`, `top_n_items` (with type hints)
- [x] `mape`, `holdout_split`, `backtest_mape` evaluation helpers
- [x] `seasonal_naive_forecast` + `backtest_baseline_mape` baseline (2026-11-15)
- [x] pytest suite: 7 passing, 1 skipped when Prophet isn't installed
- [x] `requirements.txt`, plus a how-to-run section in the README
- [x] Prophet-vs-baseline comparison on 5 real series: `scripts/compare_baseline.py`, results in
      `outputs/baseline_comparison.csv` and the README. Prophet wins on all 5 (MAPE 9–23% vs 20–39%). (2026-11-16)
- [x] Full test suite verified with Prophet installed: 8 passed, 0 skipped (2026-11-16)
- [x] GitHub Actions workflow `.github/workflows/tests.yml` runs `pytest` on every push and PR
      (pandas + pytest only; the Prophet test skips). Verified locally: 7 passed, 1 skipped. (2026-11-19)
- [x] `select_series` and `build_forecast_summary` added to `forecast.py` (the notebook's per-item loop), with
      3 new tests that use a stub forecaster so they don't need Prophet. Suite: 11 passed. (2026-11-20)
- [x] `02_store_item_demand_forecast.ipynb` now imports from `forecast.py`, reads `../data/train.csv` (the old
      `store_item_demand_data/` path didn't exist in the repo), writes to `../outputs/`, and was re-run top to bottom.
      `store1_top5_forecast_summary.csv` changed by at most 0.02 on items 2 and 5. The original inline code gives the
      same new numbers under Prophet 1.5.0, so the change comes from the Prophet version, not the refactor. (2026-11-20)
- [x] `ruff check .` (rules E, F, I; config in `ruff.toml`, notebooks excluded) added to the CI workflow. Passes. (2026-11-20)
- [x] Pinned `requirements.txt` (prophet 1.5.0, cmdstanpy 1.3.2, pandas 3.1.1, numpy 2.4.6, pytest 9.2.0, ruff 0.17.6);
      CI installs the same pandas/pytest/ruff versions. Re-ran `scripts/compare_baseline.py` with the pins: output
      identical to the committed `baseline_comparison.csv`. Tests: 11 passed; ruff: clean. (2026-11-21)
- [x] README folder structure fixed: real notebook names, plus `forecast.py`, `scripts/`, `tests/`, `TASKS.md`,
      rendered as a code block so the tree no longer collapses into one line. (2026-11-21)
- [x] `test_build_forecast_summary_with_prophet_matches_committed_output`: runs the notebook's real Prophet path on
      store 1 / item 1 from `data/train.csv` and checks it against the committed `store1_top5_forecast_summary.csv` row
      (±0.05). Skips without Prophet, so CI is unaffected. Tests: 12 passed with Prophet; 10 passed, 2 skipped without. (2026-11-22)

- [x] Renamed `notebooks/Automobile Demand Forecasting .ipynb` to `notebooks/01_automobile_demand_forecast.ipynb`
      (no more trailing space) and updated the README tree. Tests: 10 passed, 2 skipped (no Prophet); ruff: clean. (2026-11-23)
- [x] `plot_forecast(history, forecast, path, title)` in `forecast.py` (matplotlib `Agg`, draws observed sales,
      forecast and the `yhat_lower`/`yhat_upper` band) plus `scripts/plot_forecasts.py`, which renders
      `outputs/store1_item1_forecast.png` and `outputs/store1_item15_forecast.png` from `data/train.csv`. The README's
      fake "Top5Items" image now shows these two real charts. New test `test_plot_forecast_writes_png` checks a valid PNG
      is written; matplotlib 3.11.2 pinned in `requirements.txt` and CI. Tests: 13 passed with Prophet; ruff: clean. (2026-11-24)

- [x] All README placeholder images replaced. `fit_forecast(..., return_model=True)` now also returns the fitted
      Prophet model; new `plot_components(model, forecast, path)` saves Prophet's trend/weekly/yearly chart.
      `scripts/plot_forecasts.py` now also writes `outputs/store1_item1_components.png` and
      `outputs/brake_pads_forecast.png` (history from `data/sales_data.csv`, forecast from the saved
      `Brake Pads_forecast.csv`). The components chart confirms the README's "Monday low, weekend high" claim.
      New test `test_plot_components_writes_png`. Tests: 14 passed with Prophet; ruff: clean. (2026-11-25)

- [x] mypy type-checking. `fit_forecast` now has two `typing.overload` signatures, so mypy knows
      `return_model=True` gives `(Prophet, DataFrame)` and the default gives a `DataFrame`. Checked by hand that
      `fit_forecast(df, return_model=True)["yhat"]` is now an error. `plot_components` takes a typed `Prophet`.
      `mypy.ini` checks `forecast.py` and `scripts/` (Prophet has no stubs, so its import is ignored). mypy 2.4.1 and
      pandas-stubs added to `requirements.txt` and CI (`mypy` step after `ruff`). mypy: clean; ruff: clean;
      tests: 11 passed, 3 skipped (no Prophet). (2026-11-26)

- [x] `backtest_all(data, holdout=90, limit=None, forecaster=None)` in `forecast.py`: backtests Prophet and the
      seasonal-naive baseline on every store-item pair. `backtest_mape` now takes a `forecaster` argument (same
      pattern as `build_forecast_summary`), so the new `test_backtest_all_with_stub_forecaster` runs without Prophet.
      `scripts/backtest_all.py [--limit N]` writes `outputs/backtest_mape.csv`. Result on all 500 series: Prophet wins
      **500/500**, median MAPE 13.2% vs 25.1%; the store 1/item 1 row matches `baseline_comparison.csv` exactly.
      README updated. Tests: 15 passed with Prophet; ruff and mypy clean. (2026-11-27)

- [x] `plot_mape_distribution(results, path, bins=30)` in `forecast.py`: overlaid Prophet vs seasonal-naive MAPE
      histograms with dashed median lines (shared bin edges so bars line up; raises `ValueError` on missing columns).
      `scripts/plot_mape.py` renders `outputs/backtest_mape_distribution.png` from the CSV (no Prophet needed); the chart
      is embedded in the README's baseline section. Worst-series finding: Prophet's 5 worst series are all among the
      20 lowest-volume series (~13–17 sales/day vs median 50); Spearman ρ(volume, MAPE) = −0.93 across all 500.
      2 new tests. Tests: 14 passed, 3 skipped (no Prophet); ruff and mypy clean. (2026-11-29)

- [x] `wape(actual, predicted)` in `forecast.py` (sum of |errors| / sum of actuals × 100; raises on all-zero actuals).
      `backtest_mape` and `backtest_baseline_mape` now share `_model_holdout` / `_baseline_holdout`, so `backtest_all`
      scores each forecast once and adds `prophet_wape` and `seasonal_naive_wape` columns. 3 new tests (hand-computed
      value, volume weighting vs MAPE, all-zero error) plus WAPE checks in the `backtest_all` stub test. Re-ran all 500
      series: MAPE columns identical to the previous CSV; Prophet wins 500/500 on WAPE too (median 12.2% vs 22.0%).
      **Finding:** the volume–error correlation does *not* drop (Spearman ρ = −0.93 for both MAPE and WAPE), so
      low-volume series really are harder relative to their size, not just penalised by MAPE. README updated.
      Tests: 20 passed with Prophet; ruff and mypy clean. (2026-11-30)

- [x] Poisson noise floor (2026-12-04). New in `forecast.py`: `poisson_mad(lam)` (exact closed form
      `2·e^(−λ)·λ^(⌊λ⌋+1)/⌊λ⌋!`, in log space), `poisson_wape_floor(expected)`, `add_noise_floor(results, data)`
      and `plot_wape_vs_floor(results, path)`. `scripts/noise_floor.py` writes `outputs/noise_floor.csv` and
      `outputs/wape_vs_noise_floor.png` from the committed CSV + `data/train.csv` (no Prophet). 5 new tests, including
      `poisson_mad(1) == 2/e` and a check against a brute-force sum. **Finding:** Prophet's WAPE is a median 1.10× the
      floor (408/500 within 1.2×). On the 20 lowest-volume series it is 1.03× (20.1% vs 19.0%), so their high error is
      mostly irreducible noise. The ratio rises slightly with volume (ρ = +0.35; 1.17× on the 20 busiest series), so
      any remaining gains are on high-volume series. The baseline sits at ~2×. README updated with the chart.
      Tests: 22 passed, 3 skipped (no Prophet); ruff and mypy clean.

- [x] Residual check on the series furthest above the floor (2026-12-06). New in `forecast.py`:
      `holdout_residuals(df, holdout, forecaster)` (per-day `date`, `weekday`, `actual`, `yhat`, `residual`) and
      `residual_profile(residuals)` (`bias`, `trend_per_30d`, `weekday_spread`, `resid_std`). 2 new tests use a
      seasonal-naive stub on a trending series and check that the profile reports the missed trend with zero weekday spread.
      `scripts/residuals.py` writes `outputs/residual_profile.csv` and `outputs/residuals_worst.png`.
      The script also refits 50 random series and writes the weekly cross-series mean residual to
      `outputs/residual_weekly_common.csv`.
      **Finding 1:** for the 5 worst series, weekday spread (median 7.75) and linear trend (median −1.95/30d) are
      within what simulated noise of the same size gives (spread ≈ 8.5, trend SD ≈ 1.4). Prophet's weekday shape and trend are fine.
      **Finding 2:** the series miss on the *same dates*. Across 50 random series the week ending 2017-12-10 is −9.5% of
      sales (z ≈ −10.6), the week ending 2017-11-26 is +3.9% (z ≈ 4.3), and 12% of residual variance is common to all of them.
      The remaining error is a calendar effect shared by every store and item (late November to early December). Prophet's
      smooth yearly seasonality can't fit a sharp, week-long shift like that.
      Tests: 27 passed with Prophet; ruff and mypy clean.

- [x] US holidays tested, and they don't help (2026-12-07). `fit_forecast(..., add_holidays=True)` calls
      `model.add_country_holidays("US")`; new Prophet-only test checks it adds `holidays` / `Christmas Day` columns.
      `scripts/holiday_effect.py` refits the same 50-series sample as `residuals.py` with and without holidays and writes
      `outputs/holiday_wape.csv` and `outputs/holiday_weekly_common.csv`.
      **Result:** median WAPE 13.85% → 13.96% (holidays better on only 16/50 series). The week ending 2017-12-10 moves
      from −9.49% to −9.10%, and the shared share of residual variance stays at 0.117. Built-in holidays are single days,
      so they can't fit a week-long shift.
      **But the shift recurs every year.** In total daily sales, the late-November week runs +6% to +13% above its
      5-week average in every year 2013–2017, and the following week runs −10% to −14%. So it can be learned from
      history; it just needs a multi-day event.
      Tests: 28 passed with Prophet; ruff and mypy clean.

- [x] Month-of-year steps fix most of the shared calendar miss (2026-12-09). Before building the planned Thanksgiving
      event, checked total daily sales around Thanksgiving for 2013–2017: the drop starts on **1 December every year**
      (3 to 8 days after Thanksgiving depending on the year), so it is a month boundary, not a holiday. Month means
      relative to each year's average are almost identical every year (Nov ≈ 1.06, Dec ≈ 0.75, Jul ≈ 1.28, Aug ≈ 1.14),
      i.e. the data has step-shaped monthly multipliers that Prophet's smooth yearly Fourier terms blur.
      New in `forecast.py`: `month_dummies(dates)` (`month_2`..`month_12`, January baseline) and
      `fit_forecast(..., monthly_steps=True)`, which adds them as Prophet regressors (months are known in advance, so
      this is safe for real forecasts). `scripts/holiday_effect.py` now runs a third `monthly` variant.
      2 new tests: one-hot columns and index without Prophet, and a Prophet test that fits a sharp 20→10 drop on 1 Dec.
      **Result on the 50-series sample:** median WAPE 13.85% → **13.36%**, better on **48/50** series; shared share of
      residual variance 0.117 → **0.041**; week ending 2017-11-26 +3.90% → +0.20%; week ending 2017-12-10 −9.49% → −5.25%.
      December is still under-predicted by 3–5%: additive regressors give a fixed drop in units, but the real effect is a
      percentage of a growing level.
      Tests: 30 passed with Prophet; ruff and mypy clean.

- [x] Multiplicative monthly steps, checked on all 500 series (2026-12-10). `fit_forecast(..., seasonality_mode=
      "additive"|"multiplicative")` is passed to `Prophet(...)` and to the month regressors (`mode=`); an unknown mode
      raises `ValueError` before Prophet is imported. 2 new tests: the bad-mode error (no Prophet) and a Prophet test where a
      50% December drop on a doubling level fits as ~0.5× in both 2015 and 2017. `scripts/holiday_effect.py` has a
      `monthly_mult` variant; `scripts/backtest_all.py --monthly {additive,multiplicative}` and
      `scripts/noise_floor.py --input ...` write suffixed files, so the plain-Prophet outputs are unchanged (checked).
      **50-series sample:** week ending 2017-12-10 −5.25% → **−0.45%**, median WAPE 13.36% → **13.08%** (both success
      criteria met). Multiplicative beats additive on only 27/50 series and runs ~+1.5–1.9% high in late December.
      **All 500 series:** better than plain Prophet on **436/500**, median WAPE 12.2% → **11.5%**, MAPE 13.2% → 12.1%,
      noise-floor ratio **1.10× → 1.04×** (481/500 within 1.2×). README has a new "Why monthly steps?" section with the
      month-multiplier table and before/after weekly residuals. Tests: 32 passed with Prophet; ruff and mypy clean.

- [x] Monthly steps are now the default forecast path (2026-12-11). New `fit_monthly_forecast(df, periods)` in
      `forecast.py` (= `fit_forecast(..., monthly_steps=True, seasonality_mode="multiplicative")`); `build_forecast_summary`
      uses it when no `forecaster` is given, and `scripts/plot_forecasts.py` fits the same model. Re-executed
      `02_store_item_demand_forecast.ipynb` top to bottom (nbconvert) and re-rendered the store 1 item 1/15 forecast and
      components charts. `store1_top5_forecast_summary.csv` changed: each item's Jan–Mar forecast is now 9–13% below
      its Oct–Dec average (was 5–8%), the same item order. The Prophet smoke test reads that CSV, so it updates with it.
      2 new tests: the default forecaster is `fit_monthly_forecast` (monkeypatched, no Prophet) and a Prophet test that a
      50% December step fits as ~0.5× November. Tests: 34 passed with Prophet; 27 passed, 7 skipped without (CI setup);
      ruff and mypy clean.
      **Spotted:** in the new components chart the yearly Fourier curve still wiggles ±20% on top of the month steps, so
      the two terms overlap. See the next step.

- [x] Weaker yearly curve on top of monthly steps (2026-12-12). `fit_forecast(..., yearly_seasonality="auto"|False|int)`
      is passed to `Prophet(yearly_seasonality=...)`; 0, negative ints and other strings raise `ValueError` before Prophet is
      imported. `scripts/holiday_effect.py` has two new variants on top of `monthly_mult`: `yearly_off` (no Fourier
      curve) and `yearly_low` (3 terms); `outputs/holiday_wape.csv` / `holiday_weekly_common.csv` gain those columns
      (the existing columns are unchanged). 2 new tests (4 cases): bad values rejected (no Prophet), and a Prophet test
      that `False` drops the `yearly` component while month steps still fit the December drop, and `3` sets fourier_order 3.
      **50-series sample:** median WAPE `monthly_mult` 13.08% → **12.88%** (`yearly_off`) / 12.92% (`yearly_low`);
      better on 36/50 and 37/50 series; shared residual variance 0.036 → 0.035; week ending 2017-12-10 −0.45% → −0.19%.
      Success criterion met by both; `yearly_off` is best and simplest (month steps carry the yearly shape on their own).
      Tests: 38 passed with Prophet; ruff and mypy clean.

- [x] `yearly_off` checked on all 500 series (2026-12-14). `scripts/backtest_all.py --monthly multiplicative --yearly off`
      (new flag; `--yearly off` without `--monthly` is rejected) writes `outputs/backtest_mape_monthly_multiplicative_yearly_off.csv`;
      `scripts/noise_floor.py --input ...` writes the matching `noise_floor_..._yearly_off.csv` / `.png`. Existing outputs unchanged.
      **Result:** better than the current default (`monthly_mult`) on **348/500** series, but only by a median **0.085** WAPE points
      (mean 0.10). Median WAPE **11.51%** vs 11.50% (so the "median below 11.5%" criterion is *not* met), median MAPE 12.08% → 11.96%,
      noise-floor ratio 1.04× (unchanged), Prophet still wins 500/500 vs seasonal naive. The 50-series gain (13.08% → 12.88%) mostly
      didn't carry over: it's a consistent but tiny improvement. **Default left as is**; see the decision item below.
      Tests: 38 passed with Prophet; ruff and mypy clean.

- [x] The 64 series where monthly steps were worse are noise, not a pattern (2026-12-15). `scripts/monthly_losers.py`
      (reads the two committed `noise_floor*.csv` files, no Prophet) writes `outputs/monthly_steps_losers.csv`.
      **Result:** the losses are small (median +0.30 WAPE points, max +1.07) next to the gains on the other 436
      (median −0.76). They lean low-volume: 23 of the 100 lowest-volume series got worse vs 7 of the 100 busiest (median
      40 vs 53 sales/day), which is where the noise floor is highest. No store has more than 9 of the 64, and no item is worse in more
      than 4 of the 10 stores, so there is no store- or item-specific pattern to model. Monthly steps stay as they are.
      ruff clean; mypy clean on the new script.

- [x] `mase(actual, predicted, history, season=7)` (2026-12-23), scaled by the seasonal-naive miss on the training data.
      Raises `ValueError` for `season < 1`, too little history, or history that repeats exactly. `backtest_all` adds
      `prophet_mase` / `seasonal_naive_mase` (NaN where undefined, so one flat series can't stop a full run). Re-ran the
      three 500-series backtests: every existing column is identical, and the backtest and noise-floor CSVs gain the MASE columns.
      **Result:** median MASE 0.77 (plain) → **0.72** (monthly steps, the default); 0.72 with `yearly_off` too; baseline 1.36.
      Below 1.0 on 500/500. **Finding:** with monthly steps, MASE is unrelated to volume (ρ = −0.02 vs −0.94 for WAPE), so
      it is the metric to use when comparing products. README updated. 5 new test cases.
      Tests: 43 passed with Prophet; ruff and mypy clean.

- [x] `01_automobile_demand_forecast.ipynb` now imports `forecast.py` too (2026-12-25). New `select_product(data, product)`
      (daily `date`/`sales` totals over regions); the notebook uses it with `fit_forecast` and `summarize_change`, reads and
      writes `../data/` and `../outputs/`, and was re-run top to bottom. `sales_data.csv` and `product_demand_summary.csv`
      are unchanged.
      **Bug found and fixed:** the committed `Brake Pads_forecast.csv` actually held the *Air Filter* forecast (exact match).
      The old notebook reused the name `forecast` in its all-products loop, and the save cell had been run after it. The file
      and the README's `brake_pads_forecast.png` are regenerated (30-day mean 384.9 -> 418.7, which matches the summary), and
      `test_brake_pads_forecast_file_matches_summary` fails on the old file.
      Ruff now lints the notebooks as well. Tests: 45 passed with Prophet; ruff and mypy clean.

- [x] Plain `pytest` works, and README Part 1 matches its data (2026-12-26).
      **Bug fixed:** the README says to run `pytest`, but that failed with `ModuleNotFoundError: No module named 'forecast'`.
      CI and earlier health checks missed it because they ran `python -m pytest`, which adds the repo root to the path.
      New `pytest.ini` sets `pythonpath = .`, and CI now runs plain `pytest` so the documented command is the tested one.
      Part 1's "Key Insights" no longer claims seasonality in random data or a "top 5" that covers all five products;
      the column list now includes `Region`, and the folder tree lists `residuals.py` and `monthly_losers.py`.

- [x] `top_n_items` fixed and `series_scorecard` added (2026-12-30).
      **Bug fixed:** `top_n_items(summary)` raised `KeyError: 'forecasted_sales'` on `build_forecast_summary` output, whose
      column is `Forecasted Sales`. The old test used a made-up column name, so it never noticed. The default now matches,
      and a new test chains the two functions. `series_scorecard(results, store, item)` returns `wape`, `mase` and
      `floor_ratio` for one series. Tests: 47 passed with Prophet; ruff and mypy clean.

## Weekly review (2026-12-31)
- **No code changes here.** Health check: 47 passed with Prophet, ruff and mypy clean, still 0 behind `main`, still no PR.
- **Focus moved to `Customer-Churn-Analysis`**, because everything left in this repo waits on the merge. Its task list is an
  issue in that repo. Main finding: its `Predictions.csv` flags 378 of 411 new customers as churners, probably because of the
  lifetime `Total_*` columns; without them the model flags 144.
- **Found in `AmEx-Credit-Risk-Model`:** the train/test split is by monthly row (1,107,082 rows, 91,783 customers), so the same
  customer appears in both sides and the reported 0.98 test AUC is probably too high. Fix: keep one row per
  customer, or split with `GroupShuffleSplit` on `customer_ID`. Do this after the churn work.
- The stalled list, PR text and next steps below still apply.

## Weekly review (2026-12-30)
- **Progress since 2026-12-28:** the `top_n_items` fix and `series_scorecard` (above), which was piece 1 of the dashboard.
- **Health check today (Prophet installed):** 47 passed; `ruff check .` and `mypy` clean; 0 behind `main`; no PR open.
  No new commits on the `tigermind` or `integrated-patient-system` branches below.
- **Stalled, in order of what to do first:**
  1. This repo: `feat/forecast-module` is finished but unmerged, with no PR ever opened.
  2. `tigermind`: `ci-unit-tests` (7 commits, 2026-12-03) and `typed-guardrails` (3 commits, 2026-12-08) are not in `main`.
     Each merges cleanly alone, but together they conflict in `backend/tests/test_guardrails.py`. Merge `ci-unit-tests` first,
     then resolve by keeping the `typed-guardrails` version (same file plus one extra test). `ci-unit-tests` already
     contains `phase-5-eval-ci` and the `tests-chunk` changes, so those two need no separate merge.
  3. `integrated-patient-system`: `feature/v5-new-version` is 47 commits ahead of `main` (last commit 2026-12-03).
  4. `AmEx-Credit-Risk-Model` and `Customer-Churn-Analysis`: one notebook each, no tests or `requirements.txt`; untouched since
     2026-01-12 and 2025-09-26. Good candidates for the next project after this one merges.
- **This week's focus:** (1) open and merge the PR with the text below; (2) on a fresh branch off the merged `main`,
  build the Streamlit dashboard's `app.py` (see "Next step").

### Ready-to-paste PR
Link: https://github.com/Madhan120-prog/smart-inventory-forecasting/compare/main...feat/forecast-module?expand=1

**Title:** Forecast module, tests/CI, 500-series backtest and monthly-step seasonality

**Body:**
> - Moves the forecasting logic out of the notebooks into `forecast.py` (typed, mypy-checked); both notebooks import it.
> - Adds pytest (47 tests with Prophet) plus a GitHub Actions workflow running pytest, ruff and mypy.
> - Backtests all 500 store-item series: Prophet beats seasonal naive on 500/500.
> - Multiplicative month-of-year steps are the new default: median WAPE 12.2% → 11.5%, 1.04× the Poisson noise floor, MASE below 1.0 on 500/500.
> - README: real charts, "Why monthly steps?" section, how to run.
>
> Closes #1

## Earlier weekly reviews (2026-12-13 to 2026-12-28, condensed)
- 12-13: residual check → holidays (no help) → monthly steps (median WAPE 12.2% → 11.5% on all 500 series).
- 12-14: `yearly_off` checked on all 500 series: tiny gain (~0.1 WAPE points), default left unchanged.
- 12-15: the 64 series where monthly steps did worse turned out to be noise. Accuracy work closed.
- 12-17: no changes; merge flagged as the only blocker.
- 12-19: no changes; added ready-to-paste PR text.
- 12-20: no changes; health check passed.
- 12-21: no changes; dropped the redundant `load_series` step (`select_series` already does it), added the `mase` spec.
- 12-22: replaced the deprecated `dt.weekday`; health check passed.
- 12-23: added `mase` and re-ran the three 500-series backtests with it.
- 12-24: no code changes; worked out the `tigermind` merge order.
- 12-25: automobile notebook moved onto `forecast.py`; Brake Pads forecast file fixed.
- 12-26: plain `pytest` fixed; README Part 1 corrected.
- 12-28: no code changes; wrote the dashboard spec.

## Next step (pick this up first)
- [ ] **Open a PR from `feat/forecast-module` into `main` and merge it.** This is still the blocker (carried over
      since October): `main` hasn't changed since 2025-11-10, so none of the module, tests or results show on the public repo.
      Takes ~5 minutes: review the diff on GitHub, then merge. (Still not opened as of 2026-12-30; the branch fast-forwards cleanly and the PR text is ready above.)
      The PR now gets a green/red CI check, so you can see the tests pass before merging.
- [ ] **Decide on `yearly_off` (5 min).** On all 500 series it is better on 348/500 but only by ~0.1 WAPE points, and the
      median is flat (11.51% vs 11.50%). Recommendation: adopt it for simplicity (one fewer overlapping component; month steps carry
      the yearly shape), *or* keep the current default and call accuracy done. If adopting: add `yearly_seasonality=False` in
      `fit_monthly_forecast`, update its docstring numbers, re-run the notebook and `scripts/plot_forecasts.py`, and check the
      components chart has no yearly panel. Either way, stop tuning: the ratio to the Poisson noise floor is already 1.04×.
- [ ] **Then: Streamlit dashboard, on a new branch off the merged `main`.**
  - Scores: `series_scorecard(results, store, item)` is ready. Pass it `outputs/noise_floor_monthly_multiplicative.csv`,
    **not** `outputs/noise_floor.csv` (that one scores plain Prophet, not the default model).
  - `app.py`: store and item pickers, the `plot_forecast` chart, the scorecard, and a top-5 table for the store
    (`build_forecast_summary` + `top_n_items`). One fit takes about 0.6 s, so the 50-item table needs roughly 30 s: wrap it
    in `st.cache_data` and run it from a button. `plot_forecast` only writes a file, so save to a temp path and use `st.image`.
  - **Done when:** `streamlit run app.py` works from the repo root, `streamlit` is pinned in
    `requirements.txt`, and the README has a run line and a screenshot.

## Housekeeping
- [ ] Decide whether the 17 MB `data/train.csv` stays in git (or `.gitignore` it and add a download note)
- [ ] Delete the five stale weekly-plan branches listed above
- [ ] Issue #1 still shows the November plan, which is finished except for the merge. `Closes #1` in the PR text closes it on merge.
