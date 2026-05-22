"""
time_series_analysis.py

This script performs a comprehensive quantitative Time Series Analysis on historical
stock price data. It cleans, preprocesses, and conducts structured investigations
into trend dynamics, moving averages, daily returns distributions, rolling volatility
regimes, volume-volatility correlations, and monthly seasonality patterns.
It also implements a benchmark shifted Simple Moving Average forecasting model.

It saves 8 highly customized, premium-grade charts in outputs/charts/ and outputs
clean, professional analytical reports in the CLI terminal.

Created for: Synent Technologies Data Science Internship - Task 7
Author: ANSH
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# 0. DESIGN SYSTEM & VISUAL STYLE (Premium Dark Theme)
# ==============================================================================
THEME_BG = "#0D1117"          # Core dark background slate
THEME_CARD_BG = "#161B22"     # Card panel background
THEME_TEXT_COLOR = "#C9D1D9"  # Muted silver-white text
THEME_ACCENT_1 = "#58A6FF"    # Electric Blue (Primary price data)
THEME_ACCENT_2 = "#FF7B72"    # Vibrant Coral (Long-term trend / Bearish cues)
THEME_ACCENT_3 = "#7EE787"    # Neon Emerald (Short-term trend / Bullish cues)
THEME_ACCENT_4 = "#D2A8FF"    # Soft Lavender (Risk metrics / Volatility)
THEME_GRID_COLOR = "#21262D"  # Subtle separator lines

def apply_premium_style():
    """
    Applies custom visual styling parameters to Matplotlib to ensure
    high-contrast, professional, and visually stunning charts matching 
    proprietary trading platforms.
    """
    plt.rcParams["figure.facecolor"] = THEME_BG
    plt.rcParams["axes.facecolor"] = THEME_CARD_BG
    plt.rcParams["axes.edgecolor"] = THEME_GRID_COLOR
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.color"] = THEME_GRID_COLOR
    plt.rcParams["grid.alpha"] = 0.5
    plt.rcParams["text.color"] = THEME_TEXT_COLOR
    plt.rcParams["axes.labelcolor"] = THEME_TEXT_COLOR
    plt.rcParams["xtick.color"] = THEME_TEXT_COLOR
    plt.rcParams["ytick.color"] = THEME_TEXT_COLOR
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"]
    plt.rcParams["figure.autolayout"] = True

# ==============================================================================
# 1. DATA LOADING & ROBUST PREPROCESSING
# ==============================================================================
def load_and_preprocess_data(file_path: str) -> pd.DataFrame:
    """
    Loads stock price CSV, cleans and normalizes headers, handles missing index
    structures, removes duplicate dates, fills empty values using dual imputation,
    and returns a cleaned DataFrame.

    Parameters
    ----------
    file_path : str
        Absolute or relative path to the CSV dataset.

    Returns
    -------
    pd.DataFrame
        Chronologically sorted and preprocessed stock price dataset.
    """
    print("\n" + "=" * 80)
    print(" [STEP 1] DATA LOADING & ROBUST PREPROCESSING")
    print("=" * 80)

    if not os.path.exists(file_path):
        print(f"[ERROR] Target file not found: {file_path}")
        print("\n" + "!" * 80)
        print(" ACTION REQUIRED:")
        print(" Please generate the dummy dataset first by running:")
        print("   python src/generate_dummy_data.py")
        print(" Or place your own dataset at 'data/NFLX.csv'.")
        print("!" * 80 + "\n")
        sys.exit(1)

    print(f"[INFO] Load Phase: Reading records from '{file_path}'...")
    df = pd.read_csv(file_path)

    # A. Clean header spaces
    df.columns = df.columns.str.strip()
    print(f"[INFO] Columns detected: {list(df.columns)}")

    # B. Identify Date Column
    date_col = next((c for c in df.columns if c.lower() == "date" or "date" in c.lower()), None)
    if date_col is None:
        raise ValueError("[CRITICAL] Failed to identify Date column in header array.")
    
    if date_col != "Date":
        df = df.rename(columns={date_col: "Date"})
        print(f"[INFO] Standardized Date column header from '{date_col}' to 'Date'")
        
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    
    # C. Validate dates and sort
    initial_rows = len(df)
    df = df.dropna(subset=["Date"])
    if len(df) < initial_rows:
        print(f"[WARNING] Dropped {initial_rows - len(df)} records containing invalid date formats.")

    df = df.sort_values(by="Date")

    # D. Deduplication
    duplicates = df.duplicated(subset=["Date"]).sum()
    if duplicates > 0:
        print(f"[WARNING] Found {duplicates} duplicate date index records. Keeping first occurrence.")
        df = df.drop_duplicates(subset=["Date"], keep="first")

    df.set_index("Date", inplace=True)

    # E. Identify and Standardize Close Price column
    close_col = None
    cols_lower = [c.lower() for c in df.columns]
    
    if "close" in cols_lower:
        close_col = df.columns[cols_lower.index("close")]
    elif "adj close" in cols_lower:
        close_col = df.columns[cols_lower.index("adj close")]
    else:
        for col in df.columns:
            if "close" in col.lower():
                close_col = col
                break
        if close_col is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                close_col = numeric_cols[0]
                print(f"[WARNING] Close column not located. Defaulting to: '{close_col}'")
            else:
                raise ValueError("[CRITICAL] No numerical columns available for time series analysis.")

    if close_col != "Close":
        df["Close"] = df[close_col]
        print(f"[INFO] Using '{close_col}' as core stock Closing Price ('Close')")

    # F. Missing Value Imputation
    nulls = df.isnull().sum().sum()
    if nulls > 0:
        print(f"[WARNING] Found {nulls} missing values in dataset. Imputing via FFill -> BFill.")
        df = df.ffill().bfill()
        
    # G. Display Cleaned ASCII Stats Table
    print("\n" + "-" * 40)
    print("PREPROCESSED DATASET EXECUTIVE SUMMARY:")
    print("-" * 40)
    print(f"  - Time Series Span  : {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}")
    print(f"  - Total Trading Days: {len(df)} sessions")
    print(f"  - Standard Columns  : {list(df.columns)}")
    print("-" * 40)
    
    print("\n[KEY METRIC DESCRIPTIVE STATISTICS]")
    stats_df = df.describe().round(2)
    print(stats_df.to_string())
    print("=" * 80)
    
    return df

# ==============================================================================
# 2. TREND & MOVING AVERAGE ANALYSIS
# ==============================================================================
def analyze_trends_and_ma(df: pd.DataFrame, charts_dir: str):
    """
    Computes short-term (30-day) and long-term (100-day) Simple Moving Averages,
    identifies bullish/bearish crossover triggers, prints overall timeline returns,
    and exports high-quality charts.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed stock price dataset.
    charts_dir : str
        Directory to save generated visual charts.
    """
    print("\n" + "=" * 80)
    print(" [STEP 2] TREND & MOVING AVERAGE ANALYSIS")
    print("=" * 80)
    
    # 1. Compute rolling averages
    print("[INFO] Computing 30-Day and 100-Day Simple Moving Averages...")
    df["30_Day_SMA"] = df["Close"].rolling(window=30).mean()
    df["100_Day_SMA"] = df["Close"].rolling(window=100).mean()
    
    # 2. Compute returns statistics
    start_p = df["Close"].iloc[0]
    end_p = df["Close"].iloc[-1]
    total_ret = ((end_p - start_p) / start_p) * 100
    peak_p = df["Close"].max()
    peak_date = df["Close"].idxmax().strftime("%Y-%m-%d")
    trough_p = df["Close"].min()
    trough_date = df["Close"].idxmin().strftime("%Y-%m-%d")
    
    print("\n" + "-" * 50)
    print("MARKET TREND PERFORMANCE METRICS:")
    print("-" * 50)
    print(f"  - Initial Closing Price  : ${start_p:.2f}")
    print(f"  - Final Closing Price    : ${end_p:.2f}")
    print(f"  - Period Nominal Return  : {total_ret:+.2f}%")
    print(f"  - Historical Peak Close  : ${peak_p:.2f} on {peak_date}")
    print(f"  - Historical Trough Close: ${trough_p:.2f} on {trough_date}")
    print("-" * 50)
    
    # --------------------------------------------------------------------------
    # Chart 1: Closing Price Over Time
    # --------------------------------------------------------------------------
    print("[INFO] Generating Chart 1: Closing Price timeline...")
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df["Close"], label="Closing Price", color=THEME_ACCENT_1, linewidth=2)
    plt.fill_between(df.index, df["Close"], alpha=0.12, color=THEME_ACCENT_1)
    
    plt.title("Stock Closing Price Historical Timeline", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Date", fontsize=10, labelpad=8)
    plt.ylabel("Price ($)", fontsize=10, labelpad=8)
    plt.legend(loc="upper left", framealpha=0.85, facecolor=THEME_CARD_BG, edgecolor=THEME_GRID_COLOR)
    plt.tight_layout()
    c1_path = os.path.join(charts_dir, "01_closing_price.png")
    plt.savefig(c1_path, dpi=150, facecolor=THEME_BG)
    plt.close()
    print(f"[CHART] Exported: '{c1_path}'")
    
    # --------------------------------------------------------------------------
    # Chart 2: Moving Average Crossovers (Golden & Death Cross)
    # --------------------------------------------------------------------------
    print("[INFO] Generating Chart 2: SMA Trend Crossover analysis...")
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df["Close"], label="Closing Price", color=THEME_ACCENT_1, alpha=0.25, linewidth=1.5)
    plt.plot(df.index, df["30_Day_SMA"], label="30-Day SMA (Short-term Momentum)", color=THEME_ACCENT_3, linewidth=2)
    plt.plot(df.index, df["100_Day_SMA"], label="100-Day SMA (Long-term Trend)", color=THEME_ACCENT_2, linewidth=2)
    
    # Derive Crossovers
    df["SMA_diff"] = df["30_Day_SMA"] - df["100_Day_SMA"]
    df["SMA_diff_prev"] = df["SMA_diff"].shift(1)
    
    golden_crosses = df[(df["SMA_diff"] > 0) & (df["SMA_diff_prev"] <= 0)]
    death_crosses = df[(df["SMA_diff"] < 0) & (df["SMA_diff_prev"] >= 0)]
    
    if not golden_crosses.empty:
        plt.scatter(golden_crosses.index, golden_crosses["30_Day_SMA"], color="#00FF00", marker="^", s=100, label="Golden Cross (Bullish)", zorder=5)
        print(f"  - Golden Cross Signals Triggers: {len(golden_crosses)} occurrences detected.")
    if not death_crosses.empty:
        plt.scatter(death_crosses.index, death_crosses["30_Day_SMA"], color="#FF0000", marker="v", s=100, label="Death Cross (Bearish)", zorder=5)
        print(f"  - Death Cross Signals Triggers: {len(death_crosses)} occurrences detected.")
        
    df.drop(columns=["SMA_diff", "SMA_diff_prev"], inplace=True)
    
    plt.title("Stock Price Trend & Moving Average Crossover Indicators", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Date", fontsize=10, labelpad=8)
    plt.ylabel("Price ($)", fontsize=10, labelpad=8)
    plt.legend(loc="upper left", framealpha=0.85, facecolor=THEME_CARD_BG, edgecolor=THEME_GRID_COLOR)
    plt.tight_layout()
    c2_path = os.path.join(charts_dir, "02_moving_averages.png")
    plt.savefig(c2_path, dpi=150, facecolor=THEME_BG)
    plt.close()
    print(f"[CHART] Exported: '{c2_path}'")
    print("=" * 80)

# ==============================================================================
# 3. DAILY RETURNS & ROLLING VOLATILITY ANALYSIS
# ==============================================================================
def analyze_returns_and_volatility(df: pd.DataFrame, charts_dir: str):
    """
    Calculates percentage daily returns, standardizes statistical return distributions,
    computes 30-day annualized rolling volatility, and exports charts.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed stock price dataset.
    charts_dir : str
        Directory to save generated charts.
    """
    print("\n" + "=" * 80)
    print(" [STEP 3] DAILY RETURNS & ROLLING VOLATILITY ANALYSIS")
    print("=" * 80)
    
    # 1. Compute Returns & Volatility
    print("[INFO] Computing daily returns and 30-day rolling annualized volatility...")
    df["Daily_Return"] = df["Close"].pct_change()
    df["30_Day_Volatility"] = df["Daily_Return"].rolling(window=30).std()
    df["30_Day_Ann_Volatility"] = df["30_Day_Volatility"] * np.sqrt(252)
    
    avg_ret = df["Daily_Return"].mean()
    std_ret = df["Daily_Return"].std()
    ann_vol = std_ret * np.sqrt(252)
    max_g = df["Daily_Return"].max()
    max_g_d = df["Daily_Return"].idxmax().strftime("%Y-%m-%d")
    max_l = df["Daily_Return"].min()
    max_l_d = df["Daily_Return"].idxmin().strftime("%Y-%m-%d")
    
    print("\n" + "-" * 50)
    print("PORTFOLIO RISK & VOLATILITY SCORES:")
    print("-" * 50)
    print(f"  - Average Daily Return        : {avg_ret * 100:+.4f}%")
    print(f"  - Standard Deviation (Daily)  : {std_ret * 100:.3f}%")
    print(f"  - Historical Annual Volatility: {ann_vol * 100:.2f}%")
    print(f"  - Extreme Single-Day Gain     : {max_g * 100:+.2f}% on {max_g_d}")
    print(f"  - Extreme Single-Day Loss     : {max_l * 100:.2f}% on {max_l_d}")
    print("-" * 50)
    
    # --------------------------------------------------------------------------
    # Chart 3: Daily Returns Timeline
    # --------------------------------------------------------------------------
    print("[INFO] Generating Chart 3: Daily returns timeline...")
    plt.figure(figsize=(12, 5))
    plt.plot(df.index, df["Daily_Return"], label="Daily Return", color=THEME_ACCENT_1, alpha=0.55, linewidth=0.9)
    plt.axhline(0, color=THEME_ACCENT_2, linestyle="--", linewidth=1.2, alpha=0.7, label="Zero Profit Threshold")
    
    plt.title("Historical Daily Returns Timeline", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Date", fontsize=10, labelpad=8)
    plt.ylabel("Return (%)", fontsize=10, labelpad=8)
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.1%}'.format(y)))
    plt.legend(loc="upper left", framealpha=0.85, facecolor=THEME_CARD_BG, edgecolor=THEME_GRID_COLOR)
    plt.tight_layout()
    c3_path = os.path.join(charts_dir, "03_daily_returns.png")
    plt.savefig(c3_path, dpi=150, facecolor=THEME_BG)
    plt.close()
    print(f"[CHART] Exported: '{c3_path}'")
    
    # --------------------------------------------------------------------------
    # Chart 4: Daily Return Distribution (Bell Curve)
    # --------------------------------------------------------------------------
    print("[INFO] Generating Chart 4: Volatility Bell Curve distribution...")
    plt.figure(figsize=(10, 6))
    clean_rets = df["Daily_Return"].dropna()
    
    sns.histplot(clean_rets, bins=60, kde=True, color=THEME_ACCENT_4, edgecolor=THEME_BG, alpha=0.6, line_kws={"linewidth": 2})
    
    plt.axvline(avg_ret, color="#FF007F", linestyle="-", linewidth=1.8, label=f"Mean Return ({avg_ret*100:.3f}%)")
    plt.axvline(avg_ret - std_ret, color="#FFA500", linestyle="--", linewidth=1.2, label=f"-1 Std Dev ({(avg_ret-std_ret)*100:.2f}%)")
    plt.axvline(avg_ret + std_ret, color="#FFA500", linestyle="--", linewidth=1.2, label=f"+1 Std Dev ({(avg_ret+std_ret)*100:.2f}%)")
    
    plt.title("Daily Return Distribution (Volatility Bell Curve)", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Daily Return (%)", fontsize=10, labelpad=8)
    plt.ylabel("Frequency Count", fontsize=10, labelpad=8)
    plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: '{:.1%}'.format(x)))
    plt.legend(loc="upper right", framealpha=0.85, facecolor=THEME_CARD_BG, edgecolor=THEME_GRID_COLOR)
    plt.tight_layout()
    c4_path = os.path.join(charts_dir, "04_return_distribution.png")
    plt.savefig(c4_path, dpi=150, facecolor=THEME_BG)
    plt.close()
    print(f"[CHART] Exported: '{c4_path}'")
    
    # --------------------------------------------------------------------------
    # Chart 5: Annualized Volatility timeline
    # --------------------------------------------------------------------------
    print("[INFO] Generating Chart 5: 30-Day Rolling Annualized Volatility...")
    plt.figure(figsize=(12, 5))
    plt.plot(df.index, df["30_Day_Ann_Volatility"], label="30-Day Annualized Volatility", color=THEME_ACCENT_4, linewidth=2)
    plt.fill_between(df.index, df["30_Day_Ann_Volatility"], alpha=0.12, color=THEME_ACCENT_4)
    
    mean_vol = df["30_Day_Ann_Volatility"].mean()
    plt.axhline(mean_vol, color=THEME_ACCENT_2, linestyle="--", linewidth=1.2, label=f"Average Volatility ({mean_vol*100:.2f}%)")
    
    plt.title("30-Day Rolling Annualized Volatility Over Time", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Date", fontsize=10, labelpad=8)
    plt.ylabel("Annualized Volatility (%)", fontsize=10, labelpad=8)
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.1%}'.format(y)))
    plt.legend(loc="upper left", framealpha=0.85, facecolor=THEME_CARD_BG, edgecolor=THEME_GRID_COLOR)
    plt.tight_layout()
    c5_path = os.path.join(charts_dir, "05_rolling_volatility.png")
    plt.savefig(c5_path, dpi=150, facecolor=THEME_BG)
    plt.close()
    print(f"[CHART] Exported: '{c5_path}'")
    print("=" * 80)

# ==============================================================================
# 4. TRADING VOLUME ANALYSIS
# ==============================================================================
def analyze_trading_volume(df: pd.DataFrame, charts_dir: str):
    """
    Examines volume dynamics, computes Pearson correlation scores between absolute returns 
    and daily trading volume, and exports charts.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed stock price dataset.
    charts_dir : str
        Directory to save generated charts.
    """
    print("\n" + "=" * 80)
    print(" [STEP 4] TRADING VOLUME ANALYSIS")
    print("=" * 80)
    
    if "Volume" not in df.columns:
        print("[WARNING] Volume column omitted in dataset. Skipping volume analysis.")
        return
        
    avg_vol = df["Volume"].mean()
    max_vol = df["Volume"].max()
    max_vol_d = df["Volume"].idxmax().strftime("%Y-%m-%d")
    
    # Pearson Correlation Coefficient
    abs_rets = df["Daily_Return"].abs()
    corr = abs_rets.corr(df["Volume"])
    
    print("\n" + "-" * 50)
    print("MARKET LIQUIDITY & VOLUME DYNAMICS:")
    print("-" * 50)
    print(f"  - Mean Daily Session Vol  : {avg_vol:,.0f} shares")
    print(f"  - Historical Volume Peak  : {max_vol:,.0f} shares on {max_vol_d}")
    print(f"  - Volatility-Volume Corr  : {corr:.4f}")
    
    # Interpretation Checkpoint
    if corr > 0.35:
        print("  - Insight Interpretation  : High positive correlation. Heavy trading volume accompanies volatility spikes.")
    elif corr > 0.15:
        print("  - Insight Interpretation  : Moderate correlation. Some volume expansion occurs on active pricing days.")
    else:
        print("  - Insight Interpretation  : Weak correlation. Volume shifts independently of daily pricing magnitude.")
    print("-" * 50)
    
    # --------------------------------------------------------------------------
    # Chart 6: Trading Volume timeline (Color coded)
    # --------------------------------------------------------------------------
    print("[INFO] Generating Chart 6: Trading Volume and Volume SMA timeline...")
    plt.figure(figsize=(12, 5))
    
    # Up sessions green, down sessions red
    is_up_session = (df["Close"] >= df["Open"]) if "Open" in df.columns else (df["Daily_Return"] >= 0)
    colors = np.where(is_up_session, THEME_ACCENT_3, THEME_ACCENT_2)
    
    plt.bar(df.index, df["Volume"], width=1.0, color=colors, alpha=0.55, label="Volume (Green = Up, Red = Down)")
    
    # 30-Day Volume SMA
    df["Volume_30_SMA"] = df["Volume"].rolling(window=30).mean()
    plt.plot(df.index, df["Volume_30_SMA"], color=THEME_ACCENT_1, linewidth=1.5, label="30-Day Volume SMA")
    df.drop(columns=["Volume_30_SMA"], inplace=True)
    
    plt.title("Trading Volume & Moving Average Over Time", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Date", fontsize=10, labelpad=8)
    plt.ylabel("Volume (Shares Traded)", fontsize=10, labelpad=8)
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:,.0f}'.format(y)))
    plt.legend(loc="upper left", framealpha=0.85, facecolor=THEME_CARD_BG, edgecolor=THEME_GRID_COLOR)
    plt.tight_layout()
    c6_path = os.path.join(charts_dir, "06_trading_volume.png")
    plt.savefig(c6_path, dpi=150, facecolor=THEME_BG)
    plt.close()
    print(f"[CHART] Exported: '{c6_path}'")
    print("=" * 80)

# ==============================================================================
# 5. SEASONALITY ANALYSIS
# ==============================================================================
def analyze_seasonality(df: pd.DataFrame, charts_dir: str):
    """
    Examines monthly seasonal aggregation properties, aggregates average prices/returns
    by calendar month, identifies historical anomalies, and exports charts.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed stock price dataset.
    charts_dir : str
        Directory to save generated charts.
    """
    print("\n" + "=" * 80)
    print(" [STEP 5] SEASONALITY ANALYSIS")
    print("=" * 80)
    
    df_temp = df.copy()
    df_temp["Month"] = df_temp.index.month
    
    monthly_data = df_temp.groupby("Month").agg(
        Avg_Close=("Close", "mean"),
        Avg_Return=("Daily_Return", "mean")
    ).reset_index()
    
    month_names = ["January", "February", "March", "April", "May", "June", 
                   "July", "August", "September", "October", "November", "December"]
    monthly_data["Month_Name"] = [month_names[m-1] for m in monthly_data["Month"]]
    
    print("\nMONTHLY SEASONALITY METRIC DISTRIBUTION TABLE:")
    print(f" {'Month':<12} | {'Avg Close Price':<16} | {'Avg Daily Return':<18}")
    print("-" * 55)
    for _, row in monthly_data.iterrows():
        print(f" {row['Month_Name']:<12} | ${row['Avg_Close']:14.2f} | {row['Avg_Return']*100:+16.4f}%")
    print("-" * 55)
        
    best_row = monthly_data.loc[monthly_data["Avg_Return"].idxmax()]
    worst_row = monthly_data.loc[monthly_data["Avg_Return"].idxmin()]
    
    print(f"\n[INSIGHT] Seasonal Peak Performer: {best_row['Month_Name']} ({best_row['Avg_Return']*100:+.4f}% mean daily return)")
    print(f"[INSIGHT] Seasonal Trough Performer: {worst_row['Month_Name']} ({worst_row['Avg_Return']*100:+.4f}% mean daily return)")
    
    # --------------------------------------------------------------------------
    # Chart 7: Seasonality Average Close Prices
    # --------------------------------------------------------------------------
    print("[INFO] Generating Chart 7: Seasonality Monthly Close comparison...")
    plt.figure(figsize=(10, 6))
    
    bars = plt.bar(monthly_data["Month_Name"], monthly_data["Avg_Close"], 
                   color=THEME_ACCENT_1, edgecolor=THEME_GRID_COLOR, alpha=0.8)
    
    # Color highlight peak green & trough red
    best_idx = monthly_data["Month_Name"].tolist().index(best_row["Month_Name"])
    worst_idx = monthly_data["Month_Name"].tolist().index(worst_row["Month_Name"])
    
    bars[best_idx].set_color(THEME_ACCENT_3)
    bars[best_idx].set_label(f"Peak Return Month ({best_row['Month_Name']})")
    bars[worst_idx].set_color(THEME_ACCENT_2)
    bars[worst_idx].set_label(f"Trough Return Month ({worst_row['Month_Name']})")
    
    plt.title("Stock Price Seasonality: Monthly Average Closing Price", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Month", fontsize=10, labelpad=8)
    plt.ylabel("Average Closing Price ($)", fontsize=10, labelpad=8)
    plt.xticks(rotation=45)
    plt.legend(loc="upper left", framealpha=0.85, facecolor=THEME_CARD_BG, edgecolor=THEME_GRID_COLOR)
    plt.tight_layout()
    c7_path = os.path.join(charts_dir, "07_monthly_seasonality.png")
    plt.savefig(c7_path, dpi=150, facecolor=THEME_BG)
    plt.close()
    print(f"[CHART] Exported: '{c7_path}'")
    print("=" * 80)

# ==============================================================================
# 6. SIMPLE MOVING AVERAGE FORECASTING
# ==============================================================================
def create_simple_forecast(df: pd.DataFrame, charts_dir: str):
    """
    Implements a 1-day ahead rolling Simple Moving Average shifted benchmark forecast, 
    evaluates forecasting error metrics on a 60-day out-of-sample window, and exports charts.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed stock price dataset.
    charts_dir : str
        Directory to save generated charts.
    """
    print("\n" + "=" * 80)
    print(" [STEP 6] SIMPLE MOVING AVERAGE FORECASTING")
    print("=" * 80)
    
    forecast_days = 60
    test_df = df.iloc[-forecast_days:].copy()
    
    # 1-day ahead forecast: shifted SMA(t-1)
    test_df["Forecast"] = df["30_Day_SMA"].shift(1).iloc[-forecast_days:]
    
    # Evaluation Calculations
    errors = test_df["Close"] - test_df["Forecast"]
    mae = errors.abs().mean()
    rmse = np.sqrt((errors ** 2).mean())
    mape = (errors.abs() / test_df["Close"]).mean() * 100
    
    # Directional Movement Accuracy
    act_dir = np.sign(test_df["Close"] - test_df["Close"].shift(1))
    pred_dir = np.sign(test_df["Forecast"] - test_df["Close"].shift(1))
    correct = (act_dir == pred_dir).sum()
    dir_acc = (correct / (forecast_days - 1)) * 100
    
    print("\n" + "-" * 50)
    print(f"FORECAST ACCURACY SCORES (FINAL {forecast_days} DAYS):")
    print("-" * 50)
    print(f"  - Mean Absolute Error (MAE)   : ${mae:.2f}")
    print(f"  - Root Mean Squared Error(RMSE): ${rmse:.2f}")
    print(f"  - Mean Abs Pct Error (MAPE)   : {mape:.2f}%")
    print(f"  - Directional Trend Accuracy  : {dir_acc:.2f}%")
    
    if mape < 3.0:
        print("  - Baseline Model Evaluation   : Strong Benchmark. SMA tightly tracks short-term drift.")
    else:
        print("  - Baseline Model Evaluation   : Moderate. High price volatility induces significant lagging errors.")
    print("-" * 50)

    # --------------------------------------------------------------------------
    # Chart 8: Actual vs Forecast timeline
    # --------------------------------------------------------------------------
    print("[INFO] Generating Chart 8: Actual vs 1-Day-Ahead SMA Forecast...")
    plt.figure(figsize=(12, 6))
    
    plt.plot(test_df.index, test_df["Close"], label="Actual Close Price", color=THEME_ACCENT_1, linewidth=2, marker="o", markersize=4)
    plt.plot(test_df.index, test_df["Forecast"], label="30-Day SMA Forecast (Shifted 1D)", color=THEME_ACCENT_3, linestyle="--", linewidth=2)
    plt.fill_between(test_df.index, test_df["Close"], test_df["Forecast"], color=THEME_ACCENT_2, alpha=0.12, label="Absolute Prediction Lag Error")
    
    plt.title(f"Time Series Forecast: Actual vs Simple 30-Day SMA Forecast (Last {forecast_days} Days)", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Date", fontsize=10, labelpad=8)
    plt.ylabel("Price ($)", fontsize=10, labelpad=8)
    plt.legend(loc="upper left", framealpha=0.85, facecolor=THEME_CARD_BG, edgecolor=THEME_GRID_COLOR)
    plt.tight_layout()
    c8_path = os.path.join(charts_dir, "08_actual_vs_forecast.png")
    plt.savefig(c8_path, dpi=150, facecolor=THEME_BG)
    plt.close()
    print(f"[CHART] Exported: '{c8_path}'")
    print("=" * 80)

# ==============================================================================
# MAIN PIPELINE EXECUTION
# ==============================================================================
def main():
    """Main execution orchestrator for the analysis pipeline."""
    src_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(src_dir)
    data_file = os.path.join(project_dir, "data", "NFLX.csv")
    charts_dir = os.path.join(project_dir, "outputs", "charts")
    
    os.makedirs(charts_dir, exist_ok=True)
    
    print("\n" + "#" * 80)
    print("      SYNENT TECHNOLOGIES DATA SCIENCE INTERNSHIP - STOCK TIME SERIES PIPELINE")
    print("#" * 80)
    
    apply_premium_style()
    
    # Step-by-step execution orchestrations
    df = load_and_preprocess_data(data_file)
    analyze_trends_and_ma(df, charts_dir)
    analyze_returns_and_volatility(df, charts_dir)
    analyze_trading_volume(df, charts_dir)
    analyze_seasonality(df, charts_dir)
    create_simple_forecast(df, charts_dir)
    
    print("\n" + "#" * 80)
    print(" [ANALYSIS CONCLUDED] - ALL 8 HIGH-GRADE CHARTS EXPORTED!")
    print(f"     Target folder: {charts_dir}")
    print("#" * 80 + "\n")

if __name__ == "__main__":
    main()
