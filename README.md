# Netflix (NFLX) Stock Price Time Series Analysis

**Synent Technologies Data Science Internship - Task 7**

---

## 📌 Project Overview & Problem Statement
Predicting, analyzing, and characterizing financial asset behaviors is a cornerstone of quantitative finance, risk management, and algorithmic trading. High-frequency and daily stock price fluctuations are driven by complex, non-linear market forces, corporate actions, macroeconomics, earnings releases, and seasonal calendar anomalies.

The objective of this project is to perform a rigorous **Time Series Analysis** on the real historical daily stock price data of **Netflix, Inc. (NASDAQ: NFLX)** from February 2018 to February 2022. The analysis covers time-based trends, moving average cross-over momentum, daily returns statistical distributions, rolling volatility regimes, volume correlations, and monthly seasonality patterns. We also implement a benchmark 1-day ahead rolling Simple Moving Average (SMA) forecasting model to evaluate historical predictive power and lag.

---

## 📂 Project Structure
```text
synent-task7-stocktimeseries-ansh/
│
├── data/
│   └── NFLX.csv                         # Real historical stock price dataset for Netflix (2018-2022)
│
├── notebooks/
│   └── stock_time_series_analysis.ipynb # Rebuilt professional, highly-grained Jupyter Notebook
│
├── outputs/
│   └── charts/                          # Folder containing generated premium dark-mode charts
│       ├── 01_closing_price.png
│       ├── 02_moving_averages.png
│       ├── 03_daily_returns.png
│       ├── 04_return_distribution.png
│       ├── 05_rolling_volatility.png
│       ├── 06_trading_volume.png
│       ├── 07_monthly_seasonality.png
│       └── 08_actual_vs_forecast.png
│
├── src/
│   ├── generate_dummy_data.py           # Helper script to simulate AAPL stock using GBM (for reference)
│   ├── create_notebook.py               # Programmatic notebook creator utility
│   └── time_series_analysis.py          # Main time series analysis pipeline script
│
├── requirements.txt                     # Package dependencies
├── README.md                            # Complete guide & internship walkthrough
└── .gitignore                           # Git exclusion rules
```

---

## 📊 Dataset Details
The active dataset analyzed is a CSV containing real daily historical stock information for Netflix, Inc.
By default, the script loads from: `data/NFLX.csv`

### Dataset Summary:
*   **Time Frame**: 2018-02-05 to 2022-02-04 (1,009 active trading sessions)
*   **Columns**:
    *   `Date` (YYYY-MM-DD format, standardized as the index)
    *   `Open` (First transaction price of the day)
    *   `High` (Maximum transaction price of the day)
    *   `Low` (Minimum transaction price of the day)
    *   `Close` (Standard closing price)
    *   `Adj Close` (Adjusted closing price, taking into account stock splits and dividends)
    *   `Volume` (Number of shares traded during the day)

> [!NOTE]
> **Stochastic Reference Utility:** If you need to simulate realistic synthetic stock price data for Apple Inc. (AAPL), the project still includes `src/generate_dummy_data.py` which uses a Geometric Brownian Motion model + weekly seasonality + log-normal volume shocks.

---

## 🛠️ Tools & Libraries Used
- **Python 3.x**
- **Pandas** & **NumPy**: Data manipulation, array calculations, robust time-series resampling, and statistics.
- **Matplotlib** & **Seaborn**: Custom premium dark-themed data visualizations.
- **Scikit-Learn**: Mean Absolute Error (MAE), Root Mean Squared Error (RMSE) calculation, and forecast scoring.
- **Jupyter Notebook**: Rebuilt interactive analysis notebook.

---

## 🔄 Step-by-Step Workflow & Empirical Results

### 1. Robust Preprocessing (`time_series_analysis.py`)
- Standardizes leading/trailing spaces in header columns.
- Standardizes `Date` column header, handles formatting, sorts chronologically, and removes duplicate date records.
- Imparts dual imputation via Forward Fill (`ffill`) followed by Backward Fill (`bfill`) to resolve gaps without looking into the future.
- Standardizes the `Close` column to act as the primary analysis target.

### 2. Trend & Moving Average Crossover Analysis
- Computes the **30-Day SMA** (short-term momentum indicator) and **100-Day SMA** (long-term trend line) to smooth noise.
- **Empirical Netflix Results**:
  - **Initial Price**: \$254.26 (2018-02-05)
  - **Final Price**: \$410.17 (2022-02-04)
  - **Nominal Period Return**: **+61.32%**
  - **Historical Peak Close**: \$691.69 on 2021-11-17
  - **Historical Trough Close**: \$233.88 on 2018-12-24
  - **Crossovers**: **6 Golden Crosses** (bullish breakouts) and **7 Death Crosses** (bearish breakdowns) detected.

### 3. Daily Returns & Volatility Profiles
- Computes daily percentage returns: $R_t = (P_t - P_{t-1}) / P_{t-1}$.
- Implements a rolling 30-day annualized volatility: $\sigma_{ann} = \sigma_{daily} \times \sqrt{252}$.
- **Empirical Netflix Results**:
  - **Average Daily Return**: **+0.0831%**
  - **Annualized Historical Volatility**: **42.23%** (reflecting a typical high-beta growth tech asset).
  - **Extreme Single-Day Gain**: **+16.85%** on 2021-01-20 (post-earnings subscriber beat).
  - **Extreme Single-Day Loss**: **-21.79%** on 2022-01-21 (post-earnings guidance slowdown).

### 4. Trading Volume & Liquidity Dynamics
- Maps daily trading volume alongside a 30-day Volume SMA.
- Colors volume bars dynamically: **Green** for positive sessions (`Close >= Open`) and **Red** for negative sessions (`Close < Open`).
- Measures Pearson correlation coefficient $\rho$ between absolute daily returns $|R_t|$ and trading volume $V_t$.
- **Empirical Netflix Results**:
  - **Mean Daily Volume**: 7,570,685 shares.
  - **Volatility-Volume Correlation**: **0.5788** (Highly positive). This strongly confirms the volume-volatility relation where large price adjustments (breakouts or severe corrections) trigger elevated liquidity/trading volume.

### 5. Monthly Seasonality Study
- Groups prices and returns by calendar month to find repeating historical patterns.
- **Empirical Netflix Results**:
  - **Seasonal Peak Month**: **June** (+0.3778% mean daily return).
  - **Seasonal Trough Month**: **July** (-0.2303% mean daily return).

### 6. Simple Moving Average Forecasting
- Constructs a 1-day ahead rolling shifted forecast benchmark: $\hat{P}_{t+1} = SMA_{30}(t)$.
- Evaluates out-of-sample performance over the final 60 trading days of the dataset.
- **Empirical Netflix Results**:
  - **Mean Absolute Error (MAE)**: \$57.18
  - **Root Mean Squared Error (RMSE)**: \$74.88
  - **Mean Absolute Percentage Error (MAPE)**: **12.00%**
  - **Directional Trend Accuracy**: **40.68%**
  - **Evaluation**: Moderate benchmark. High price volatility (like the extreme 21.79% drop in Jan 2022) introduces significant tracking lag.

---

## 📈 Charts Generated (Saved in `outputs/charts/`)
Our visualization engine uses a premium dark-themed design (`#0D1117` background, `#161B22` cards, `#58A6FF` blue, `#7EE787` emerald, and `#FF7B72` coral) to mimic professional trading dashboards.

1. **`01_closing_price.png`**: Price trend over time with a semi-transparent gradient filled under the curve.
2. **`02_moving_averages.png`**: Stock Close price overlaid with 30-day and 100-day SMAs, highlighting Golden Crossover and Death Crossover buy/sell signals.
3. **`03_daily_returns.png`**: Day-to-day percentage return oscillations around the zero-return line.
4. **`04_return_distribution.png`**: Histogram/Bell Curve showing return distribution, average mean return line, and standard deviation bounds.
5. **`05_rolling_volatility.png`**: Line plot tracking 30-day rolling annualized standard deviation compared to the historical average volatility line.
6. **`06_trading_volume.png`**: Bar chart showing daily trading volume colored by price direction (green vs red bars), overlaid with a 30-day Volume SMA.
7. **`07_monthly_seasonality.png`**: Aggregate average Close price by month, with the best return month highlighted in emerald green and the worst in coral red.
8. **`08_actual_vs_forecast.png`**: Zoomed-in chart (final 60 days) comparing actual Close price vs. the shifted 30-day SMA forecast, with a filled error band highlighting tracking lag.

---

## 🚀 How to Run the Analysis

### 1. Initialize the Environment & Install Dependencies
Ensure you have Python installed, clone the project, open your terminal in the project directory, and run:
```bash
pip install -r requirements.txt
```

### 2. Run the Time Series Analysis Pipeline
Run the main pipeline to inspect the numerical prints and generate the dashboard charts:
```bash
python src/time_series_analysis.py
```
After completion, open the folder `outputs/charts/` to inspect all 8 saved premium charts!

### 3. Generate the Interactive Jupyter Notebook
To generate the latest notebook with custom Netflix parameters:
```bash
python src/create_notebook.py
```

### 4. Open and Run Jupyter
To run the analysis interactively, launch Jupyter:
```bash
jupyter notebook notebooks/stock_time_series_analysis.ipynb
```
Select the python kernel and run all cells sequentially.

---

## 🎥 Internship Demo Video Script
For your submission, a demo video showing your terminal, codebase, and charts is highly recommended. Here is a professional 3-minute script you can record:

*   **0:00 - 0:30 | Introduction**:
    > *"Hi everyone, my name is ANSH. Today, I am presenting my submission for Synent Technologies Data Science Internship Task 7: Time Series Analysis. I have developed a complete industry-grade quantitative pipeline analyzing real historical stock price data of Netflix from 2018 to 2022."*
*   **0:30 - 1:15 | Project Structure & Setup**:
    > *(Show VS Code file explorer)*
    > *"Our project structure is highly organized: we have the `data` directory holding the real Netflix historical dataset `NFLX.csv`, `src` holding our modularized Python scripts, `notebooks` containing our interactive Jupyter environment, and `outputs/charts` where our visual dashboards are generated. I've also included a Geometric Brownian Motion simulation script as an auxiliary theoretical tool."*
*   **1:15 - 2:15 | Code Execution & Analysis Pipeline**:
    > *(Run `python src/time_series_analysis.py` in the terminal)*
    > *"Let's execute the main time series pipeline. The terminal prints detailed preprocessing milestones: sorting chronologically, setting datetime index, removing duplicates, and forward-filling missing values. It then outputs trend analysis statistics, including the +61.32% nominal return, the annualized historical volatility of 42.23%—which matches the growth asset profile of Netflix—and an outstanding volume correlation of 0.5788, verifying that extreme price events occur on high volume. We also inspect monthly seasonality where June is our peak month, and validate a baseline SMA forecast showing a 12.00% MAPE over the final 60 days."*
*   **2:15 - 3:00 | Visual Dashboards & Conclusion**:
    > *(Open generated charts from `outputs/charts/` one by one)*
    > *"Here are the 8 premium-grade, dark-themed charts saved automatically. The closing price features a beautiful gradient fill. We see 30-day and 100-day SMAs with Green/Red Crossover indicators. The return distribution shows a classic financial bell curve with standard deviation bands. Volume bars are colored based on positive green or negative red days. Our monthly seasonality chart clearly highlights our best-performing and weakest months. Finally, the actual vs simple SMA forecast showcases the tracking lag of moving averages in high-volatility regimes. This project is internship-ready, completely modular, and fully documented. Thank you!"*

---

## 📤 What to Upload on GitHub
To make your repository stand out to the internship reviewers:
1.  Keep the standard folder structure: `src/`, `notebooks/`, `data/`, and `outputs/`.
2.  Do **not** upload your virtual environment files (`.venv/` or `.env` - already managed by `.gitignore`).
3.  Commit `data/NFLX.csv` so the repo is immediately clones-and-runs.
4.  Include the high-quality charts inside your `outputs/charts/` directory to make your repository profile look stunning!
