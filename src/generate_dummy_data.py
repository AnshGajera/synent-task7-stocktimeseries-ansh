"""
generate_dummy_data.py

This helper script generates a highly realistic, synthetic historical stock price dataset
to allow the stock time series analysis project to run out-of-the-box.
It simulates stock behavior using a Geometric Brownian Motion (GBM) model with added 
weekly/monthly seasonality, random price gaps, daily noise, and volume spikes.

Created for: Synent Technologies Data Science Internship - Task 7
Author: ANSH
"""

import os
import numpy as np
import pandas as pd
import sys

# ==============================================================================
# CONFIGURATION SETTINGS
# ==============================================================================
CONFIG = {
    "seed": 42,                  # Random seed for reproducibility
    "start_date": "2020-01-01",
    "end_date": "2024-12-31",
    "start_price": 150.00,       # Initial closing price ($)
    "mu": 0.12,                  # Expected annual return (drift) of 12%
    "sigma": 0.25,               # Expected annual volatility of 25%
    "trading_days": 252,         # Number of trading days in a calendar year
    "daily_vol_range": 0.015,    # 1.5% average daily trading price range
    "base_volume": 50_000_000,   # Base daily trading volume (shares)
}

def generate_stock_price_path(dates: pd.DatetimeIndex) -> np.ndarray:
    """
    Generates closing prices using a Geometric Brownian Motion (GBM) model
    with injected monthly and weekly seasonal drift factors.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        The array of business trading dates.

    Returns
    -------
    np.ndarray
        Array of simulated closing prices.
    """
    n_days = len(dates)
    price_path = np.zeros(n_days)
    price_path[0] = CONFIG["start_price"]
    
    mu = CONFIG["mu"]
    sigma = CONFIG["sigma"]
    dt = 1 / CONFIG["trading_days"]

    for t in range(1, n_days):
        day_of_week = dates[t].dayofweek
        month = dates[t].month
        
        # Subtle seasonal drift modifications representing real-world calendar anomalies
        seasonality_drift = 0.0
        if day_of_week == 4:     # Friday effect (slightly negative drift due to weekend risk)
            seasonality_drift -= 0.0005
        elif day_of_week == 0:   # Monday effect (mild positive momentum)
            seasonality_drift += 0.0003
            
        if month in [11, 12]:    # Santa Claus / Year-end rally effect (positive drift)
            seasonality_drift += 0.0004
        elif month == 9:         # September effect (historically weak month)
            seasonality_drift -= 0.0008

        # Draw a standard normal random shock
        shock = np.random.normal(0, 1)
        
        # Geometric Brownian Motion return equation:
        # ln(S_t / S_{t-1}) = (mu - 0.5 * sigma^2)*dt + sigma * sqrt(dt) * shock + seasonality
        return_t = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shock + seasonality_drift
        price_path[t] = price_path[t - 1] * np.exp(return_t)

    return price_path

def derive_ohlcv_metrics(price_path: np.ndarray, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Derives Open, High, Low, Adjusted Close, and Volume columns from simulated Closing Prices.

    Parameters
    ----------
    price_path : np.ndarray
        Simulated closing prices.
    dates : pd.DatetimeIndex
        The dates corresponding to the price path.

    Returns
    -------
    pd.DataFrame
        DataFrame with completed Open, High, Low, Close, Adj Close, and Volume columns.
    """
    n_days = len(dates)
    df = pd.DataFrame(index=dates)
    df["Close"] = price_path
    
    opens = []
    highs = []
    lows = []
    
    daily_vol = CONFIG["daily_vol_range"]
    
    for i in range(n_days):
        close_val = price_path[i]
        prev_close = price_path[i - 1] if i > 0 else CONFIG["start_price"]
        
        # Open price incorporates a small morning gap
        gap = np.random.normal(0, 0.002)
        open_val = prev_close * (1 + gap)
        
        # Boundaries for High/Low values
        max_val = max(open_val, close_val)
        min_val = min(open_val, close_val)
        
        # High must be >= max(Open, Close)
        high_val = max_val * (1 + abs(np.random.normal(0.005, daily_vol * 0.4)))
        # Low must be <= min(Open, Close)
        low_val = min_val * (1 - abs(np.random.normal(0.005, daily_vol * 0.4)))
        
        opens.append(open_val)
        highs.append(high_val)
        lows.append(low_val)
        
    df["Open"] = opens
    df["High"] = highs
    df["Low"] = lows
    
    # Adj Close simulates gradual dividend payouts (discounting close prices over time)
    df["Adj Close"] = df["Close"] * np.linspace(0.95, 1.00, n_days)
    
    # Volatility and shock-driven trading volume simulation
    base_vol = CONFIG["base_volume"]
    volumes = []
    
    # Pre-select indices that represent high-impact corporate news spike days (3% of trading days)
    news_spike_indices = set(np.random.choice(n_days, size=int(n_days * 0.03), replace=False))
    
    for i in range(n_days):
        daily_return = abs((df["Close"].iloc[i] - df["Open"].iloc[i]) / df["Open"].iloc[i])
        
        # Volatility factor - volume expands during high price dispersion days
        vol_factor = 1 + daily_return * 20
        noise = np.random.lognormal(0, 0.3)
        
        # News spike multiplier
        spike = np.random.uniform(2.0, 4.0) if i in news_spike_indices else 1.0
        
        vol_i = int(base_vol * vol_factor * noise * spike)
        volumes.append(vol_i)
        
    df["Volume"] = volumes
    
    # Round pricing values to standard double decimal format
    cols_to_round = ["Open", "High", "Low", "Close", "Adj Close"]
    df[cols_to_round] = df[cols_to_round].round(2)
    df["Volume"] = df["Volume"].astype(int)
    
    return df

def main():
    """Main execution function to construct the synthetic stock price dataset."""
    print("=" * 70)
    print("[START] SYNENT STOCK TIME SERIES - realistic dummy data generator")
    print("=" * 70)
    
    np.random.seed(CONFIG["seed"])
    
    # 1. Establish project directory and data directory paths
    src_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(src_dir)
    data_dir = os.path.join(project_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    output_file_path = os.path.join(data_dir, "stock_price.csv")
    
    # 2. Generate chronological trading dates (Monday to Friday, excluding weekends)
    print(f"[INFO] Generating trading calendar from {CONFIG['start_date']} to {CONFIG['end_date']}...")
    dates = pd.date_range(start=CONFIG["start_date"], end=CONFIG["end_date"], freq="B")
    n_days = len(dates)
    
    # 3. Simulate Closing Price path
    print("[INFO] Simulating Closing Price using Geometric Brownian Motion (GBM)...")
    price_path = generate_stock_price_path(dates)
    
    # 4. Fill detailed OHLCV values
    print("[INFO] Simulating High, Low, Open, Adj Close and Volume columns...")
    df = derive_ohlcv_metrics(price_path, dates)
    
    # 5. Statistics Verification & Logs
    df_returns = df["Close"].pct_change().dropna()
    avg_daily_return = df_returns.mean()
    daily_volatility = df_returns.std()
    annualized_volatility = daily_volatility * np.sqrt(CONFIG["trading_days"])
    
    print("\n" + "-" * 50)
    print("GENERATED DATASET STATISTICAL QUALITY ASSURANCE:")
    print("-" * 50)
    print(f" * Total Trading Sessions   : {n_days} days")
    print(f" * Initial Closing Price    : ${df['Close'].iloc[0]:.2f}")
    print(f" * Final Closing Price      : ${df['Close'].iloc[-1]:.2f}")
    print(f" * Total Horizon return     : {((df['Close'].iloc[-1] - df['Close'].iloc[0]) / df['Close'].iloc[0])*100:+.2f}%")
    print(f" * Average Daily Return     : {avg_daily_return * 100:+.4f}%")
    print(f" * Simulated Daily Vol      : {daily_volatility * 100:.4f}%")
    print(f" * Simulated Annualized Vol : {annualized_volatility * 100:.2f}% (Target: {CONFIG['sigma']*100:.2f}%)")
    print("-" * 50 + "\n")
    
    # 6. Save to CSV
    df.index.name = "Date"
    df.reset_index(inplace=True)
    
    try:
        df.to_csv(output_file_path, index=False)
        print(f"[SUCCESS] Success! Realistic stock price dataset successfully written to:")
        print(f"   -> '{output_file_path}'\n")
    except Exception as e:
        print(f"[ERROR] Failed to save dataset to disk: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
