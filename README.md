


# 🧠 Smart Inventory Forecasting  
*A practical data forecasting project combining real-world datasets, predictive modeling, and visualization.*

---

## 🪄 Overview  
This project is all about **predicting product demand** using time-series forecasting.  
I worked on two related datasets to explore how forecasting can help businesses maintain better inventory levels and prevent overstocking or shortages.

It’s divided into two parts:
1. **Automobile Demand Forecasting** — using synthetic automobile sales data (custom-built dataset).  
2. **Store Item Demand Forecasting (Kaggle Dataset)** — applying Prophet to real-world retail sales data to forecast item-wise demand across stores.

Both analyses are based on **Facebook Prophet**, which models trends, weekly and yearly seasonality, and produces confidence intervals for predictions.

Through these two studies, my goal was to understand:
- How demand fluctuates over time,
- How to visualize patterns like seasonality and trends,
- And how predictive models can assist businesses in restocking decisions.

---

## 🏎️ Part 1: Automobile Demand Forecasting  

### 🎯 Objective  
Forecast the sales demand for various automobile spare parts such as brake pads, oil filters, air filters, spark plugs, etc.  
The idea was to help a retailer predict **which automobile components are likely to go out of stock soon**, based on past demand.

### 🧩 Dataset Details  
- **Type:** Custom synthetic dataset created for experimentation.  
- **Columns:**  
  - `Date` — Daily sales date  
  - `Product` — Item name (e.g., Brake Pads, Spark Plug)  
  - `Region` — Sales region (East, West, North, South)  
  - `Units_Sold` — Number of units sold per day  

### ⚙️ Approach  
- Aggregated daily sales data for each product.  
- Trained a **Prophet model** per product to capture sales trend and seasonal cycles.  
- Forecasted demand for the next 30 days.  
- Calculated % change between recent and forecasted periods to identify stock risks.

### 📈 Key Insights  
- The data is random by design (three months of random daily counts), so there is no real seasonality or service cycle to find. This part shows the workflow; the real findings are in Part 2.  
- Comparing each product's past and forecasted average shows how a **demand spike** or **drop** would be flagged (`outputs/product_demand_summary.csv`).  
- Predicted demand for all five products is compared in a bar chart.

### 🖼️ Sample Output  
![Brake Pads forecast](outputs/brake_pads_forecast.png)  
*Daily Brake Pads units sold across all regions (grey) and the notebook's saved 30-day Prophet forecast
(`outputs/Brake Pads_forecast.csv`, blue). The sales data is synthetic (random daily counts), so the forecast is close to flat.*

---

## 🏬 Part 2: Store Item Demand Forecasting (Kaggle Dataset)  

### 🎯 Objective  
Use Kaggle’s **Store Item Demand Forecasting Challenge** dataset to forecast the next 90 days of sales for each store-item combination.  
This dataset provided a more realistic scenario of retail demand with large-scale daily sales.

### 🧩 Dataset Details  
- **Source:** [Kaggle – Store Item Demand Forecasting Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only/data)  
- **Files Used:**  
  - `train.csv` — historical sales data  
  - `test.csv` — dates to forecast  
  - `sample_submission.csv` — submission format for forecasts  
- **Columns:**  
  - `date` — Sales date  
  - `store` — Store ID  
  - `item` — Item ID  
  - `sales` — Units sold  

### ⚙️ Approach  
- Loaded and cleaned the dataset with **Pandas**.  
- Created a Prophet model for each store-item combination.  
- Modeled **trend**, **weekly**, and **yearly seasonality** patterns.  
- Forecasted demand for the next 90 days.  
- Identified **top 5 items per store** with highest future average daily sales.

### 🧠 Example Insight  
For **Store 1**, the model predicted that:
- Item `2` and Item `3` have the highest future demand.
- Demand patterns show a consistent upward trend from 2013–2018.
- Mondays typically have the lowest sales, while weekends peak slightly higher.

### 🖼️ Forecast Components Example  
![Store 1, item 1 components: trend, weekly and yearly](outputs/store1_item1_components.png)  
*Components of the default model (Prophet with multiplicative monthly steps, see "Why monthly steps?" below) for
Store 1, item 1: steady growth from 2013 to 2018 (trend), a Monday low and Sunday high each week (weekly), and the
month-of-year steps (bottom panel) carrying the yearly shape: lowest in January, peaking in June–July, and the drop on
1 December. The smooth yearly curve (third panel) is now only a leftover ±20% wiggle on top of the steps.*

### 🧾 Forecast Result  
![Store 1, item 1 forecast](outputs/store1_item1_forecast.png)  
![Store 1, item 15 forecast](outputs/store1_item15_forecast.png)  
*Last year of observed sales (grey) and the 90-day forecast with its uncertainty band (blue) for two Store 1 items, from
the default model (`forecast.fit_monthly_forecast`: Prophet with multiplicative monthly steps). Regenerate with
`python scripts/plot_forecasts.py`. The top-5 table is in `outputs/store1_top5_forecast_summary.csv`: with monthly steps
every item's Jan–Mar 2018 forecast is 9–13% below its Oct–Dec 2017 average (plain Prophet said 5–8%), because January–March
are the year's lowest months.*

---

## ▶️ How to Run
```bash
pip install -r requirements.txt
pytest                      # unit tests for forecast.py (Prophet test skips if not installed)
jupyter notebook notebooks/ # open the forecasting notebooks
```
Reusable logic lives in `forecast.py` (`fit_forecast`, `summarize_change`, `top_n_items`, `mape`, `wape`, `mase`,
`poisson_wape_floor`, `add_noise_floor`).

---

## 📏 Does Prophet Beat a Simple Baseline?
Backtest on the last 90 days of five store/item series from `data/train.csv`, comparing Prophet
against a seasonal-naive baseline (repeat last week's daily sales). Lower MAPE is better.

| Store | Item | Prophet MAPE (%) | Seasonal-naive MAPE (%) |
|------:|-----:|-----------------:|------------------------:|
| 1  | 1  | 23.26 | 39.13 |
| 1  | 15 | 9.68  | 19.57 |
| 2  | 28 | 9.26  | 24.97 |
| 5  | 10 | 12.16 | 21.96 |
| 10 | 45 | 11.00 | 22.17 |

Prophet roughly halves the baseline's error on every series tested. Reproduce with
`python scripts/compare_baseline.py` (writes `outputs/baseline_comparison.csv`).

**Across all 500 store-item series** (90-day holdout), Prophet beats the seasonal-naive baseline on
**500 of 500**, with a median MAPE of **13.2%** vs **25.1%** (mean 14.2% vs 26.1%). Reproduce with
`python scripts/backtest_all.py` (a few minutes; add `--limit N` for a quick subset), which writes
`outputs/backtest_mape.csv`.

![Histogram of per-series MAPE: Prophet clusters around 13%, seasonal naive around 25%](outputs/backtest_mape_distribution.png)

The two distributions barely overlap. Prophet's worst series (store 7 / item 27, 31.2%) is still better than the
baseline's median. Prophet's five worst series are all among the 20 lowest-volume series (about 13 to 17 sales/day
vs a median of 50), and across all 500 series lower volume goes with higher MAPE (Spearman ρ = −0.93).
Regenerate the chart with `python scripts/plot_mape.py` (reads the CSV, no Prophet needed).

**Is that just MAPE being unfair to small numbers?** No. `backtest_mape.csv` also has WAPE (total absolute error
divided by total sales, so each day counts by its volume and zero-sales days don't break it). Prophet still wins
500/500 on WAPE, with a median of **12.2%** vs **22.0%**, and WAPE is just as tied to volume as MAPE is
(ρ = −0.93 for Prophet, −0.71 for the baseline). So the low-volume series are harder to forecast relative to
their size. The metric isn't exaggerating that. This is what you'd expect if daily sales behave roughly like
counts, where noise as a share of the mean shrinks as volume grows.

**How close is Prophet to the best possible?** If daily sales are Poisson, even a forecast that knew each day's true
mean would still miss by the noise alone, and that miss as a share of sales shrinks like 1/√volume. `add_noise_floor`
in `forecast.py` computes that floor for every series (exact Poisson mean absolute deviation, using the holdout days
as the estimate of each day's mean) and compares it with Prophet's WAPE:

![WAPE vs mean daily sales: Prophet sits just above the Poisson noise floor; seasonal naive sits well above it](outputs/wape_vs_noise_floor.png)

Prophet's WAPE is a median **1.10×** the floor (range 0.86–1.46; 408 of 500 series within 1.2×). On the 20
lowest-volume series it is **1.03×** the floor (20.1% vs 19.0%), so their higher error is almost entirely noise
and there is little left to gain there. The ratio actually rises a little with volume (Spearman ρ = +0.35;
1.17× on the 20 highest-volume series), so the remaining headroom is on the **busy** series. The seasonal-naive
baseline sits at about 2× the floor. Some ratios below 1.0 show the floor is an estimate, not a hard limit.
Reproduce with `python scripts/noise_floor.py` (writes `outputs/noise_floor.csv`, no Prophet needed).

**Is the remaining gap a pattern or noise?** `holdout_residuals` and `residual_profile` in `forecast.py` break a
series' holdout errors (actual − yhat) into a mean bias, a trend over the 90 days, and the spread between weekdays.
`scripts/residuals.py` runs them on the 5 series furthest above the floor (1.34–1.46×) and the 5 closest to it:

![Holdout residuals for the 5 series furthest above the noise floor, by date and by weekday](outputs/residuals_worst.png)

For the worst 5, the weekday spread is 5.5–9.5 sales and the linear trend is a median −1.95 sales per 30 days.
Simulated pure noise of the same size (σ ≈ 11.6 over 90 days) gives a weekday spread of about 8.5 and a trend standard
deviation of 1.4 per 30 days, so **neither the weekday shape nor a linear trend is what Prophet gets wrong.**

The left chart shows something the per-series numbers miss: the five lines rise and fall **together by date**. Refitting
50 random series confirms it. Averaged across series, the holdout residual in the week ending 10 Dec 2017 is **−9.5% of
sales** (about 10× the noise standard error of 0.9%), the week ending 26 Nov is +3.9%, and about 12% of each series'
residual variance is shared by all 50 (`outputs/residual_weekly_common.csv`). So the remaining error comes from a
**calendar effect shared by every store and item** (late November to early December), not from anything specific to
the busy series. Prophet's smooth yearly seasonality can't fit a sharp, week-long shift like that, so the next thing to
try is a holiday regressor or a feature built from total sales across all series.
Reproduce with `python scripts/residuals.py` (needs Prophet; writes `outputs/residual_profile.csv` and `outputs/residual_weekly_common.csv`).

### Why monthly steps?
US holidays don't fix that miss (`fit_forecast(add_holidays=True)`: median WAPE 13.85% → 13.96% on the 50-series
sample), because the drop isn't at Thanksgiving. It starts on **1 December every year**, and the whole dataset moves in
month-sized steps. Average daily sales in each month, as a multiple of that year's average:

| Year | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|-----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|
| 2013 | 0.67 | 0.75 | 0.92 | 1.05 | 1.13 | 1.22 | 1.27 | 1.14 | 1.06 | 0.97 | 1.06 | 0.75 |
| 2015 | 0.68 | 0.75 | 0.90 | 1.05 | 1.14 | 1.20 | 1.28 | 1.14 | 1.05 | 0.98 | 1.06 | 0.75 |
| 2017 | 0.68 | 0.75 | 0.90 | 1.06 | 1.12 | 1.21 | 1.28 | 1.13 | 1.06 | 0.98 | 1.05 | 0.76 |

The multipliers are nearly the same every year, and they are percentages of a level that keeps growing. Prophet's smooth
yearly curve blurs the step from November (1.06) to December (0.75). `fit_forecast(monthly_steps=True,
seasonality_mode="multiplicative")` adds one 0/1 regressor per month (`month_dummies`) as a percentage effect.
Months are known in advance, so this is safe for real forecasts. Mean residual across the 50-series sample, as % of sales:

| Week ending | Plain | US holidays | Monthly (additive) | Monthly (multiplicative) |
|------------:|------:|------------:|-------------------:|-------------------------:|
| 2017-11-26 | +3.90 | +3.00 | +0.20 | +1.41 |
| 2017-12-10 | −9.49 | −9.10 | −5.25 | **−0.45** |
| 2017-12-31 | −3.76 | −3.80 | −4.16 | +1.88 |
| Median WAPE | 13.85 | 13.96 | 13.36 | **13.08** |

**On all 500 series** (`python scripts/backtest_all.py --monthly multiplicative`, writes
`outputs/backtest_mape_monthly_multiplicative.csv`), multiplicative monthly steps beat plain Prophet on **436 of 500**:
median WAPE **12.2% → 11.5%**, median MAPE 13.2% → 12.1%, and still 500/500 against the baseline. Against the Poisson
noise floor (`python scripts/noise_floor.py --input outputs/backtest_mape_monthly_multiplicative.csv`), the median
ratio falls from **1.10× to 1.04×** (481 of 500 series within 1.2×; 1.17× → 1.08× on the 20 busiest series), so most
of the gap above pure noise is gone.

**A score you can compare across products: MASE.** `mase` divides the forecast's average miss by the average miss of
"same as this weekday last week" on the training data, so below 1.0 beats that reference. With monthly steps the median is
**0.72** (0.77 for plain Prophet, 1.36 for the seasonal-naive baseline over the same 90 days), and all 500 series are below
1.0 (worst: 0.93). Unlike WAPE, it isn't tied to sales volume (Spearman ρ = −0.02 vs −0.94), so slow and fast sellers
can be compared directly: Prophet improves on "last week" by about the same factor for both.

---

## 🛠️ Tools & Libraries Used  
| Category | Libraries / Tools |
|-----------|-------------------|
| Forecasting | **Facebook Prophet** |
| Data Analysis | **Pandas**, **NumPy** |
| Visualization | **Matplotlib**, **Seaborn** |
| Development | **Jupyter Notebook**, **GitHub** |
| Dataset Source | **Kaggle**, custom CSVs |

---

## 🧮 Folder Structure  

```text
smart-inventory-forecasting/
├── forecast.py                  # reusable forecasting + evaluation helpers
├── notebooks/
│   ├── 01_automobile_demand_forecast.ipynb
│   └── 02_store_item_demand_forecast.ipynb
├── scripts/
│   ├── backtest_all.py          # the same backtest on all 500 series (--monthly for month steps)
│   ├── compare_baseline.py      # Prophet vs seasonal-naive backtest
│   ├── holiday_effect.py        # plain vs holidays vs monthly steps on 50 series
│   ├── monthly_losers.py        # the 64 series where monthly steps did worse
│   ├── noise_floor.py           # Prophet WAPE vs the Poisson noise floor
│   ├── plot_forecasts.py        # renders the forecast charts in outputs/
│   ├── plot_mape.py             # renders the MAPE histogram from backtest_mape.csv
│   └── residuals.py             # holdout residual check behind the "pattern or noise?" section
├── tests/
│   └── test_forecast.py
├── data/
│   ├── sales_data.csv
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── outputs/
│   ├── backtest_mape.csv
│   ├── backtest_mape_monthly_multiplicative.csv
│   ├── backtest_mape_distribution.png
│   ├── baseline_comparison.csv
│   ├── noise_floor.csv
│   ├── noise_floor_monthly_multiplicative.csv
│   ├── residual_profile.csv
│   ├── residual_weekly_common.csv
│   ├── residuals_worst.png
│   ├── Brake Pads_forecast.csv
│   ├── product_demand_summary.csv
│   ├── brake_pads_forecast.png
│   ├── store1_item1_components.png
│   ├── store1_item1_forecast.png
│   ├── store1_item15_forecast.png
│   ├── store1_top5_forecast_summary.csv
│   └── wape_vs_noise_floor.png
├── pytest.ini                   # lets plain `pytest` find forecast.py
├── requirements.txt             # pinned versions
├── TASKS.md
└── README.md
```

---

## 💡 Key Learnings  
- Understood how **Prophet handles trend, seasonality, and uncertainty intervals**.  
- Learned to handle **real-world time-series data** efficiently.  
- Experienced the importance of **data visualization** in interpreting forecast results.  
- Improved my workflow with **GitHub and Jupyter notebooks** for clean project documentation.  

---

## 🚀 Future Improvements  
- Integrate **ARIMA / LSTM** models to compare Prophet’s performance.  
- Create a **Streamlit dashboard** for real-time forecasting visualization.  
- Expand datasets and automate retraining when new sales data arrives.  

---

## 🙋‍♂️ About Me  
I’m **Madhan Kumar Tammineni**, a Master’s student in Computer Science at the **University of Memphis**.  
I’m passionate about **data science, AI, and building practical tools** that bridge analytical thinking with real-world impact.  
This project helped me deepen my understanding of forecasting and its potential role in decision-making systems.

📧 [madhanktam@gmail.com](mailto:madhanktam@gmail.com)  
🔗 [LinkedIn](https://www.linkedin.com/in/madhan-kumar-tammineni-4487a4197)  
💻 [GitHub](https://github.com/Madhan120-prog)

---

### ⭐ If you found this project interesting, feel free to star the repo!  
Every bit of encouragement helps me continue learning and building better projects 🌱  
