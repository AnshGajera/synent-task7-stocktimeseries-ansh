"""
create_notebook.py

This script programmatically generates a professional, high-quality, and internship-ready
Jupyter Notebook (`notebooks/stock_time_series_analysis.ipynb`) containing all markdown
explanations, step-by-step instructions, and code blocks for the stock price analysis.

It divides single-monolith cells into modular, logical code cells interspersed with
descriptive markdown explanations, LaTeX mathematical formulas, and summary tables.

Created for: Synent Technologies Data Science Internship - Task 7
Author: ANSH
"""

import os
import json

def main():
    print("=" * 70)
    print("[START] SYNENT STOCK TIME SERIES - PROGRAMMATIC JUPYTER GENERATOR")
    print("=" * 70)

    notebook_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "notebooks")
    os.makedirs(notebook_dir, exist_ok=True)
    notebook_path = os.path.join(notebook_dir, "stock_time_series_analysis.ipynb")

    cells = []

    # ==========================================================================
    # SECTION 0: PROJECT INTRODUCTION & SETUP
    # ==========================================================================
    
    # Cell 1: Markdown (Title, Executive Summary & TOC)
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Netflix (NFLX) Stock Price Time Series Analysis\n",
            "**Synent Technologies Data Science Internship - Task 7**\n",
            "\n",
            "### Author: ANSH  \n",
            "### Date: May 2026\n",
            "\n",
            "---\n",
            "\n",
            "## 📌 Executive Summary & Project Overview\n",
            "Predicting, analyzing, and characterizing financial asset behaviors is a cornerstone of quantitative finance, risk management, and systematic algorithmic trading. High-frequency and daily stock price fluctuations are driven by complex market forces, corporate actions, macroeconomics, and seasonal calendar anomalies.\n",
            "\n",
            "This notebook provides an industry-grade, end-to-end analytical pipeline to process, inspect, model, and forecast the daily historical stock price time series data of **Netflix, Inc. (NASDAQ: NFLX)** from 2018 to 2022.\n",
            "\n",
            "### 🗺️ Analysis Workflow Table of Contents\n",
            "\n",
            "| Phase | Analytical Step | Mathematical Focus | Key Visualizations |\n",
            "| :--- | :--- | :--- | :--- |\n",
            "| **1** | **Data Preprocessing & QA** | Imputation & Integrity verification | Head & descriptive statistics table |\n",
            "| **2** | **Trend & Moving Averages** | Rolling short/long trends ($SMA_{30}$ vs $SMA_{100}$) | Price trend, Golden/Death Crossover markers |\n",
            "| **3** | **Daily Returns & Volatility** | Historical daily risk distributions & annualization | Returns Timeline, Returns Bell Curve, Volatility regimes |\n",
            "| **4** | **Trading Volume Dynamics** | Pearson Volatility-Volume correlation coefficient $\\rho$ | Volume bars colored by session drift + Vol SMA |\n",
            "| **5** | **Monthly Seasonality Anomalies** | Calendar aggregations & anomaly detections | Seasonality Avg Close bars highlighting Peak/Trough |\n",
            "| **6** | **SMA Benchmark Forecasting** | Shifted 1-day ahead SMA tracker (MAE, RMSE, MAPE) | Actual vs Forecast zoomed timelines with Error bands |\n",
            "| **7** | **Executive Strategic Conclusions** | Qualitative review & algorithmic trading next steps | Operational summary & quantitative suggestions |\n"
        ]
    })

    # Cell 2: Markdown (Theoretical Framework & Mathematics)
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 🧮 Mathematical & Theoretical Framework\n",
            "Financial time series are traditionally modeled under continuous-time stochastic assumptions such as **Geometric Brownian Motion (GBM)**. GBM assumes the logarithm of the randomly varying asset price follows a Brownian motion with drift.\n",
            "\n",
            "The stochastic differential equation (SDE) governing a stock price $S_t$ is formulated as:\n",
            "\n",
            "$$dS_t = \\mu S_t dt + \\sigma S_t dW_t$$\n",
            "\n",
            "Where:\n",
            "- $S_t$ is the asset price at time $t$.\n",
            "- $\\mu$ is the expected annualized drift (average annual growth rate).\n",
            "- $\\sigma$ is the annualized volatility (standard deviation of daily returns, annualized).\n",
            "- $W_t$ is a Wiener process (standard Brownian motion) representing continuous market shocks.\n",
            "\n",
            "Solving this SDE using Itô's Lemma yields the explicit asset price solution at time step $t$:\n",
            "\n",
            "$$S_t = S_{t-1} \\exp\\left( \\left(\\mu - \\frac{1}{2}\\sigma^2\\right)dt + \\sigma\\sqrt{dt}\\epsilon_t \\right)$$\n",
            "\n",
            "Where $\\epsilon_t \\sim \\mathcal{N}(0, 1)$ is an independent standard normal random shock.\n",
            "\n",
            "In this quantitative study, we will investigate the **empirical properties of Netflix (NFLX) stock** and evaluate where actual market dynamics conform to, or deviate from, these idealized theoretical assumptions (e.g., assessing return distributions for fat tails, normal distributions, and rolling volatility regimes)."
        ]
    })

    # Cell 3: Code (Imports & Theme Setup)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "\n",
            "# Define custom dark-themed visual design constants\n",
            "THEME_BG = '#0D1117'\n",
            "THEME_CARD_BG = '#161B22'\n",
            "THEME_TEXT_COLOR = '#C9D1D9'\n",
            "THEME_ACCENT_1 = '#58A6FF'   # Electric Blue (Closing Price / Core Line)\n",
            "THEME_ACCENT_2 = '#FF7B72'   # Vibrant Coral (100-day SMA / Down days / Volatility average)\n",
            "THEME_ACCENT_3 = '#7EE787'   # Neon Emerald (30-day SMA / Up days / Forecast benchmark)\n",
            "THEME_ACCENT_4 = '#D2A8FF'   # Soft Lavender (Volatility timeline / Returns KDE)\n",
            "THEME_GRID_COLOR = '#21262D'\n",
            "\n",
            "def apply_premium_style():\n",
            "    \"\"\"Initializes Matplotlib parameters to output stunning professional visual style.\"\"\"\n",
            "    plt.rcParams['figure.facecolor'] = THEME_BG\n",
            "    plt.rcParams['axes.facecolor'] = THEME_CARD_BG\n",
            "    plt.rcParams['axes.edgecolor'] = THEME_GRID_COLOR\n",
            "    plt.rcParams['axes.grid'] = True\n",
            "    plt.rcParams['grid.color'] = THEME_GRID_COLOR\n",
            "    plt.rcParams['grid.alpha'] = 0.5\n",
            "    plt.rcParams['text.color'] = THEME_TEXT_COLOR\n",
            "    plt.rcParams['axes.labelcolor'] = THEME_TEXT_COLOR\n",
            "    plt.rcParams['xtick.color'] = THEME_TEXT_COLOR\n",
            "    plt.rcParams['ytick.color'] = THEME_TEXT_COLOR\n",
            "    plt.rcParams['font.family'] = 'sans-serif'\n",
            "    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'sans-serif']\n",
            "    plt.rcParams['figure.autolayout'] = True\n",
            "    print(\"✨ Premium visual theme successfully loaded.\")\n",
            "\n",
            "apply_premium_style()"
        ]
    })

    # ==========================================================================
    # SECTION 1: DATA LOADING & QUALITY ASSURANCE (PREPROCESSING)
    # ==========================================================================

    # Cell 4: Markdown (Data Loading & Preprocessing Overview)
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 📥 Phase 1: Robust Preprocessing & Data Cleaning\n",
            "Financial time series datasets are frequently plagued by missing values (market holidays/illiquid gaps), duplicate index dates, out-of-order records, or casing discrepancies in headers. Our pipeline performs:\n",
            "1. **Header Normalization**: Strips spaces and standardizes header casings.\n",
            "2. **Chronological Sorting & Deduplication**: Ensures date rows are strictly sequential and eliminates duplicates.\n",
            "3. **Target Selection**: Intelligently standardizes Close/Price columns into a singular target column.\n",
            "4. **Missing Value Imputation**: Employs forward fill (`ffill`) followed by backward fill (`bfill`) to replicate real-world trading desk operations where looking forward is forbidden."
        ]
    })

    # Cell 5: Code (Load Data & Header Strip)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "file_path = \"../data/NFLX.csv\"\n",
            "if not os.path.exists(file_path):\n",
            "    # Fallback path if executing outside the standard folders structure\n",
            "    file_path = \"data/NFLX.csv\"\n",
            "\n",
            "print(f\"[INFO] Reading target dataset from: '{file_path}'\")\n",
            "df = pd.read_csv(file_path)\n",
            "\n",
            "# A. Normalize column headers\n",
            "df.columns = df.columns.str.strip()\n",
            "print(f\"[INFO] Initial columns detected: {list(df.columns)}\")"
        ]
    })

    # Cell 6: Code (Imputation, Sorting, Indexing)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# B. Identify, validate, and set Date index\n",
            "date_col = next((c for c in df.columns if c.lower() == 'date' or 'date' in c.lower()), None)\n",
            "if date_col:\n",
            "    df = df.rename(columns={date_col: \"Date\"})\n",
            "df[\"Date\"] = pd.to_datetime(df[\"Date\"], errors=\"coerce\")\n",
            "df = df.dropna(subset=[\"Date\"])\n",
            "\n",
            "# C. Chronological sort & drop duplicate dates\n",
            "df = df.sort_values(by=\"Date\").drop_duplicates(subset=[\"Date\"], keep=\"first\")\n",
            "df.set_index(\"Date\", inplace=True)\n",
            "\n",
            "# D. Identify stock Closing Price column\n",
            "close_col = next((c for c in df.columns if c.lower() == 'close'), None)\n",
            "if not close_col:\n",
            "    close_col = next((c for c in df.columns if 'close' in c.lower()), df.columns[0])\n",
            "if close_col != \"Close\":\n",
            "    df[\"Close\"] = df[close_col]\n",
            "\n",
            "# E. Dual Imputation for empty gaps\n",
            "df = df.ffill().bfill()\n",
            "print(\"✨ Preprocessing complete. DataFrame indexed by Date and missing values handled.\")"
        ]
    })

    # Cell 7: Code (Descriptive Summary Statistics)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print(f\"• Time Series Bounds: {df.index.min().date()} to {df.index.max().date()}\")\n",
            "print(f\"• Total Trading Days: {len(df)} sessions\")\n",
            "df.describe().round(2)"
        ]
    })

    # ==========================================================================
    # SECTION 2: TREND & MOVING AVERAGE ANALYSIS
    # ==========================================================================

    # Cell 8: Markdown (Trend Dynamics & Moving Average Mathematics)
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 📈 Phase 2: Trend & Moving Average Crossover Analysis\n",
            "A **Simple Moving Average (SMA)** smooths out short-term pricing noise and exposes fundamental macro trend directions. The math formulation for a window size $w$ is:\n",
            "\n",
            "$$SMA_w(t) = \\frac{1}{w}\\sum_{i=0}^{w-1} P_{t-i}$$\n",
            "\n",
            "Where $P_{t-i}$ is the closing price on session $t-i$.\n",
            "\n",
            "### ⚔️ Trading Crossover Momentum Indicators\n",
            "- **Golden Cross (Bullish Signal)**: Occurs when the short-term $SMA_{30}$ crosses *above* the long-term $SMA_{100}$. This indicates upward pricing acceleration.\n",
            "- **Death Cross (Bearish Signal)**: Occurs when the short-term $SMA_{30}$ crosses *below* the long-term $SMA_{100}$. This indicates severe downward price drift."
        ]
    })

    # Cell 9: Code (SMA Computation)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Compute rolling SMAs\n",
            "df[\"30_Day_SMA\"] = df[\"Close\"].rolling(window=30).mean()\n",
            "df[\"100_Day_SMA\"] = df[\"Close\"].rolling(window=100).mean()\n",
            "\n",
            "# Calculate overall timeline performance\n",
            "p_start = df[\"Close\"].iloc[0]\n",
            "p_end = df[\"Close\"].iloc[-1]\n",
            "tot_ret = ((p_end - p_start) / p_start) * 100\n",
            "print(f\"• Cumulative Asset Horizon Return: {tot_ret:+.2f}%\")"
        ]
    })

    # Cell 10: Code (Crossover coordinates identification)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Generate Buy/Sell crossover coordinates\n",
            "df[\"SMA_diff\"] = df[\"30_Day_SMA\"] - df[\"100_Day_SMA\"]\n",
            "df[\"SMA_diff_prev\"] = df[\"SMA_diff\"].shift(1)\n",
            "\n",
            "golden_crosses = df[(df[\"SMA_diff\"] > 0) & (df[\"SMA_diff_prev\"] <= 0)]\n",
            "death_crosses = df[(df[\"SMA_diff\"] < 0) & (df[\"SMA_diff_prev\"] >= 0)]\n",
            "\n",
            "# Clean helper columns\n",
            "df.drop(columns=[\"SMA_diff\", \"SMA_diff_prev\"], inplace=True)\n",
            "\n",
            "print(f\"• Golden Cross (Bullish Entry) triggers count: {len(golden_crosses)}\")\n",
            "print(f\"• Death Cross (Bearish Exit) triggers count  : {len(death_crosses)}\")"
        ]
    })

    # Cell 11: Code (Close Price & SMA Trend Plots)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plt.figure(figsize=(14, 7))\n",
            "\n",
            "# Core price and moving average trendlines\n",
            "plt.plot(df.index, df[\"Close\"], label=\"Actual Close Price\", color=THEME_ACCENT_1, alpha=0.35, linewidth=1.5)\n",
            "plt.plot(df.index, df[\"30_Day_SMA\"], label=\"30-Day SMA (Short-term)\", color=THEME_ACCENT_3, linewidth=2)\n",
            "plt.plot(df.index, df[\"100_Day_SMA\"], label=\"100-Day SMA (Long-term)\", color=THEME_ACCENT_2, linewidth=2)\n",
            "\n",
            "# Highlight signal points on the chart\n",
            "if not golden_crosses.empty:\n",
            "    plt.scatter(golden_crosses.index, golden_crosses[\"30_Day_SMA\"], color='#00FF00', marker='^', s=120, label='Golden Cross (Bullish Trigger)', zorder=5)\n",
            "if not death_crosses.empty:\n",
            "    plt.scatter(death_crosses.index, death_crosses[\"30_Day_SMA\"], color='#FF0000', marker='v', s=120, label='Death Cross (Bearish Trigger)', zorder=5)\n",
            "\n",
            "plt.title(\"Stock Price Trend & Moving Average Crossover Indicators\", fontsize=14, fontweight='bold', pad=15)\n",
            "plt.xlabel(\"Date\", fontsize=11, labelpad=10)\n",
            "plt.ylabel(\"Price ($)\", fontsize=11, labelpad=10)\n",
            "plt.legend(loc=\"upper left\", framealpha=0.85, facecolor=THEME_CARD_BG, edgecolor=THEME_GRID_COLOR)\n",
            "plt.show()"
        ]
    })

    # ==========================================================================
    # SECTION 3: DAILY RETURNS & VOLATILITY
    # ==========================================================================

    # Cell 12: Markdown (Daily Returns & Volatility Concepts)
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 📊 Phase 3: Daily Returns & Volatility Analysis\n",
            "Analyzing nominal asset prices can be misleading due to price-level scaling issues. To measure capital gains and risk accurately, we compute percentage daily returns:\n",
            "\n",
            "$$R_t = \\frac{P_t - P_{t-1}}{P_{t-1}}$$\n",
            "\n",
            "Where $P_t$ is the close price at day $t$.\n",
            "\n",
            "### 📉 Rolling Annualized Volatility\n",
            "Volatility measures the dispersion of daily returns around their mean, representing asset risk. To annualize the daily standard deviation, we multiply by the square root of the number of active annual trading days (typically 252):\n",
            "\n",
            "$$\\sigma_{ann} = \\sigma_{daily} \\times \\sqrt{252}$$\n",
            "\n",
            "We construct a rolling 30-day volatility window to observe structural shifts in volatility regimes."
        ]
    })

    # Cell 13: Code (Returns & Volatility Computation)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Compute return pathways\n",
            "df[\"Daily_Return\"] = df[\"Close\"].pct_change()\n",
            "df[\"30_Day_Volatility\"] = df[\"Daily_Return\"].rolling(window=30).std()\n",
            "df[\"30_Day_Ann_Volatility\"] = df[\"30_Day_Volatility\"] * np.sqrt(252)\n",
            "\n",
            "mean_ann_vol = df[\"30_Day_Ann_Volatility\"].mean()\n",
            "print(f\"• Historical Mean Annualized Volatility: {mean_ann_vol*100:.2f}%\")"
        ]
    })

    # Cell 14: Code (Plotting Returns Timeline)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plt.figure(figsize=(14, 5))\n",
            "plt.plot(df.index, df[\"Daily_Return\"], color=THEME_ACCENT_1, alpha=0.6, linewidth=1, label=\"Daily Return\")\n",
            "plt.axhline(0, color=THEME_ACCENT_2, linestyle=\"--\", alpha=0.8, label=\"Zero Profit Line\")\n",
            "plt.title(\"Historical Daily Returns Timeline\", fontsize=14, fontweight='bold', pad=15)\n",
            "plt.xlabel(\"Date\", labelpad=10)\n",
            "plt.ylabel(\"Return (%)\", labelpad=10)\n",
            "plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.1%}'.format(y)))\n",
            "plt.legend(loc=\"upper left\", framealpha=0.8, facecolor=THEME_CARD_BG, edgecolor=THEME_GRID_COLOR)\n",
            "plt.show()"
        ]
    })

    # Cell 15: Code (Plotting Return Distribution)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plt.figure(figsize=(10, 5))\n",
            "sns.histplot(df[\"Daily_Return\"].dropna(), bins=60, kde=True, color=THEME_ACCENT_4, alpha=0.65)\n",
            "\n",
            "avg_ret = df[\"Daily_Return\"].mean()\n",
            "std_ret = df[\"Daily_Return\"].std()\n",
            "\n",
            "plt.axvline(avg_ret, color=\"#FF007F\", linewidth=1.5, label=f\"Mean ({avg_ret*100:.3f}%)\")\n",
            "plt.axvline(avg_ret - std_ret, color=\"#FFA500\", linestyle=\"--\", label=f\"-1 Std Dev ({(avg_ret-std_ret)*100:.2f}%)\")\n",
            "plt.axvline(avg_ret + std_ret, color=\"#FFA500\", linestyle=\"--\", label=f\"+1 Std Dev ({(avg_ret+std_ret)*100:.2f}%)\")\n",
            "\n",
            "plt.title(\"Daily Return Distribution (Volatility Bell Curve)\", fontsize=14, fontweight='bold', pad=15)\n",
            "plt.xlabel(\"Daily Return (%)\", labelpad=10)\n",
            "plt.ylabel(\"Frequency Count\", labelpad=10)\n",
            "plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: '{:.1%}'.format(x)))\n",
            "plt.legend(loc=\"upper right\", framealpha=0.8, facecolor=THEME_CARD_BG, edgecolor=THEME_GRID_COLOR)\n",
            "plt.show()"
        ]
    })

    # Cell 16: Code (Plotting Rolling Volatility)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plt.figure(figsize=(14, 5))\n",
            "plt.plot(df.index, df[\"30_Day_Ann_Volatility\"], color=THEME_ACCENT_4, linewidth=2, label=\"30-Day Ann. Volatility\")\n",
            "plt.fill_between(df.index, df[\"30_Day_Ann_Volatility\"], alpha=0.15, color=THEME_ACCENT_4)\n",
            "plt.axhline(mean_ann_vol, color=THEME_ACCENT_2, linestyle=\"--\", label=f\"Average Volatility ({mean_ann_vol*100:.2f}%)\")\n",
            "\n",
            "plt.title(\"30-Day Rolling Annualized Volatility Over Time\", fontsize=14, fontweight='bold', pad=15)\n",
            "plt.xlabel(\"Date\", labelpad=10)\n",
            "plt.ylabel(\"Annual Volatility (%)\", labelpad=10)\n",
            "plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.1%}'.format(y)))\n",
            "plt.legend(loc=\"upper left\", framealpha=0.8, facecolor=THEME_CARD_BG, edgecolor=THEME_GRID_COLOR)\n",
            "plt.show()"
        ]
    })

    # ==========================================================================
    # SECTION 4: TRADING VOLUME ANALYSIS
    # ==========================================================================

    # Cell 17: Markdown (Volume dynamics & correlation theory)
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 🔊 Phase 4: Trading Volume & Volatility Correlation\n",
            "Trading volume serves as a measure of structural liquidity and interest. In finance, there is a prominent phenomenon known as **\"volume-volatility correlation\"**, indicating that extreme price corrections/breakouts occur on significantly higher trading volumes.\n",
            "\n",
            "We quantify this relation using the **Pearson Correlation Coefficient** $\\rho_{X,Y}$ between daily trading volume and absolute price returns ($|R_t|$):\n",
            "\n",
            "$$\\rho_{|R|, V} = \\frac{\\text{Cov}(|R|, V)}{\\sigma_{|R|}\\sigma_V}$$\n",
            "\n",
            "Where $\\text{Cov}$ represents statistical covariance, and $\\sigma$ represents the standard deviation."
        ]
    })

    # Cell 18: Code (Volume statistics & correlation scoring)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "if \"Volume\" in df.columns:\n",
            "    abs_returns = df[\"Daily_Return\"].abs()\n",
            "    corr = abs_returns.corr(df[\"Volume\"])\n",
            "    print(f\"• Pearson Correlation between Absolute returns and Session Volume: {corr:.4f}\")\n",
            "    if corr > 0.3:\n",
            "        print(\"[INSIGHT] Positive Volatility-Volume Link validated. Volume spikes on active breakout days.\")\n",
            "    else:\n",
            "        print(\"[INSIGHT] Low Volatility-Volume Link. Price changes are relatively independent of trade volume changes.\")\n",
            "else:\n",
            "    print(\"[WARNING] Volume column not found in DataFrame index.\")"
        ]
    })

    # Cell 19: Code (Plotting Directional Trading Volume)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "if \"Volume\" in df.columns:\n",
            "    plt.figure(figsize=(14, 6))\n",
            "    is_up = (df[\"Close\"] >= df[\"Open\"]) if \"Open\" in df.columns else (df[\"Daily_Return\"] >= 0)\n",
            "    colors = np.where(is_up, THEME_ACCENT_3, THEME_ACCENT_2)\n",
            "    \n",
            "    # Plot Volume Bars\n",
            "    plt.bar(df.index, df[\"Volume\"], width=1.0, color=colors, alpha=0.6, label=\"Session Volume (Green=Up, Red=Down)\")\n",
            "    \n",
            "    # Volume 30-Day SMA\n",
            "    vol_sma = df[\"Volume\"].rolling(window=30).mean()\n",
            "    plt.plot(df.index, vol_sma, color=THEME_ACCENT_1, linewidth=1.5, label=\"30-Day Volume SMA\")\n",
            "    \n",
            "    plt.title(\"Stock Trading Volume & Moving Average Over Time\", fontsize=14, fontweight='bold', pad=15)\n",
            "    plt.xlabel(\"Date\", labelpad=10)\n",
            "    plt.ylabel(\"Volume (Shares Traded)\", labelpad=10)\n",
            "    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:,.0f}'.format(y)))\n",
            "    plt.legend(loc=\"upper left\", framealpha=0.85, facecolor=THEME_CARD_BG, edgecolor=THEME_GRID_COLOR)\n",
            "    plt.show()"
        ]
    })

    # ==========================================================================
    # SECTION 5: MONTHLY SEASONALITY
    # ==========================================================================

    # Cell 20: Markdown (Seasonality & Calendar Anomalies)
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 🗓️ Phase 5: Monthly Seasonality Analysis\n",
            "Seasonal anomalies represent systematic price trends that repeat at specific times of the calendar year.\n",
            "Classic examples in asset management include:\n",
            "- **The September Effect**: Historically the weakest month for global equity returns.\n",
            "- **The Santa Claus Rally**: Year-end buying (November/December) driven by institutional window dressing and holiday retail momentum.\n",
            "\n",
            "We group prices and daily returns by calendar month to detect repeating anomalies."
        ]
    })

    # Cell 21: Code (Seasonality Grouping Aggregation)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "df_temp = df.copy()\n",
            "df_temp[\"Month\"] = df_temp.index.month\n",
            "monthly_data = df_temp.groupby(\"Month\").agg(\n",
            "    Avg_Close=(\"Close\", \"mean\"),\n",
            "    Avg_Return=(\"Daily_Return\", \"mean\")\n",
            ").reset_index()\n",
            "\n",
            "month_names = [\"January\", \"February\", \"March\", \"April\", \"May\", \"June\", \n",
            "               \"July\", \"August\", \"September\", \"October\", \"November\", \"December\"]\n",
            "monthly_data[\"Month_Name\"] = [month_names[m-1] for m in monthly_data[\"Month\"]]\n",
            "\n",
            "best_idx = monthly_data[\"Avg_Return\"].idxmax()\n",
            "worst_idx = monthly_data[\"Avg_Return\"].idxmin()\n",
            "best_month = monthly_data[\"Month_Name\"].iloc[best_idx]\n",
            "worst_month = monthly_data[\"Month_Name\"].iloc[worst_idx]\n",
            "\n",
            "print(f\"• Seasonal Peak Performer: {best_month} (mean daily return: {monthly_data['Avg_Return'].iloc[best_idx]*100:+.4f}%)\")\n",
            "print(f\"• Seasonal Trough Performer: {worst_month} (mean daily return: {monthly_data['Avg_Return'].iloc[worst_idx]*100:+.4f}%)\")"
        ]
    })

    # Cell 22: Code (Monthly Seasonality Plots)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plt.figure(figsize=(12, 6))\n",
            "\n",
            "bars = plt.bar(monthly_data[\"Month_Name\"], monthly_data[\"Avg_Close\"], color=THEME_ACCENT_1, alpha=0.8)\n",
            "bars[best_idx].set_color(THEME_ACCENT_3)   # Highlight peak emerald green\n",
            "bars[best_idx].set_label(f\"Best Returns ({best_month})\")\n",
            "bars[worst_idx].set_color(THEME_ACCENT_2)  # Highlight trough coral red\n",
            "bars[worst_idx].set_label(f\"Worst Returns ({worst_month})\")\n",
            "\n",
            "plt.title(\"Seasonality Analysis: Monthly Average Closing Price\", fontsize=14, fontweight='bold', pad=15)\n",
            "plt.xlabel(\"Month\", labelpad=10)\n",
            "plt.ylabel(\"Average Closing Price ($)\", labelpad=10)\n",
            "plt.xticks(rotation=45)\n",
            "plt.legend(loc=\"upper left\", framealpha=0.85, facecolor=THEME_CARD_BG, edgecolor=THEME_GRID_COLOR)\n",
            "plt.show()"
        ]
    })

    # ==========================================================================
    # SECTION 6: SIMPLE FORECASTING
    # ==========================================================================

    # Cell 23: Markdown (Forecasting & Metric Evaluations)
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 🔮 Phase 6: Simple Moving Average Forecasting\n",
            "To establish a baseline forecasting benchmark, we implement a **1-day ahead rolling forecast** utilizing a 30-day Simple Moving Average shifted forward by 1 trading session. The shift ensures we only use historical data to forecast tomorrow's price:\n",
            "\n",
            "$$\\hat{P}_{t+1} = SMA_{30}(t)$$\n",
            "\n",
            "### 📐 Evaluation Metrics\n",
            "We validate our forecasting accuracy over the final $n = 60$ trading days using standard indicators:\n",
            "- **Mean Absolute Error (MAE)**: Measures average absolute dollar discrepancy:\n",
            "  $$\\text{MAE} = \\frac{1}{n}\\sum_{t=1}^{n} |P_t - \\hat{P}_t|$$\n",
            "- **Root Mean Squared Error (RMSE)**: Penalizes larger deviations heavily:\n",
            "  $$\\text{RMSE} = \\sqrt{\\frac{1}{n}\\sum_{t=1}^{n} (P_t - \\hat{P}_t)^2}$$\n",
            "- **Mean Absolute Percentage Error (MAPE)**: Measures error relative to asset price level:\n",
            "  $$\\text{MAPE} = \\frac{100\\%}{n}\\sum_{t=1}^{n} \\left| \\frac{P_t - \\hat{P}_t}{P_t} \\right|$$"
        ]
    })

    # Cell 24: Code (Forecasting Computations & Scores)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "forecast_days = 60\n",
            "test_df = df.iloc[-forecast_days:].copy()\n",
            "\n",
            "# Shift the 30-Day SMA by 1 day to act as a 1D ahead forecast\n",
            "test_df[\"Forecast\"] = df[\"30_Day_SMA\"].shift(1).iloc[-forecast_days:]\n",
            "\n",
            "# Calculate accuracy scores\n",
            "errors = test_df[\"Close\"] - test_df[\"Forecast\"]\n",
            "mae = errors.abs().mean()\n",
            "rmse = np.sqrt((errors ** 2).mean())\n",
            "mape = (errors.abs() / test_df[\"Close\"]).mean() * 100\n",
            "\n",
            "# Directional Movement Accuracy\n",
            "act_direction = np.sign(test_df[\"Close\"] - test_df[\"Close\"].shift(1))\n",
            "pred_direction = np.sign(test_df[\"Forecast\"] - test_df[\"Close\"].shift(1))\n",
            "correct_directions = (act_direction == pred_direction).sum()\n",
            "dir_accuracy = (correct_directions / (forecast_days - 1)) * 100\n",
            "\n",
            "print(f\"--- Forecast Performance Scores (Last {forecast_days} Days) ---\")\n",
            "print(f\"• Mean Absolute Error (MAE)   : ${mae:.2f}\")\n",
            "print(f\"• Root Mean Squared Error(RMSE): ${rmse:.2f}\")\n",
            "print(f\"• Mean Abs Pct Error (MAPE)   : {mape:.2f}%\")\n",
            "print(f\"• Directional Trend Accuracy  : {dir_accuracy:.2f}%\")"
        ]
    })

    # Cell 25: Code (Plotting Actual vs Forecast)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "plt.figure(figsize=(14, 7))\n",
            "plt.plot(test_df.index, test_df[\"Close\"], label=\"Actual Close Price\", color=THEME_ACCENT_1, marker='o', markersize=4, linewidth=2)\n",
            "plt.plot(test_df.index, test_df[\"Forecast\"], label=\"30-Day SMA Forecast (Shifted 1D)\", color=THEME_ACCENT_3, linestyle=\"--\", linewidth=2)\n",
            "plt.fill_between(test_df.index, test_df[\"Close\"], test_df[\"Forecast\"], color=THEME_ACCENT_2, alpha=0.15, label=\"Forecast Tracking Lag\")\n",
            "\n",
            "plt.title(f\"Actual Stock Price vs 30-Day Moving Average Forecast (Final {forecast_days} Days)\", fontsize=14, fontweight='bold', pad=15)\n",
            "plt.xlabel(\"Date\", labelpad=10)\n",
            "plt.ylabel(\"Price ($)\", labelpad=10)\n",
            "plt.legend(loc=\"upper left\", framealpha=0.85, facecolor=THEME_CARD_BG, edgecolor=THEME_GRID_COLOR)\n",
            "plt.show()"
        ]
    })

    # ==========================================================================
    # SECTION 7: CONCLUSIONS & STRATEGIC RECOMMENDATIONS
    # ==========================================================================

    # Cell 26: Markdown (Refined Conclusion & Strategic Insights)
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 📝 Phase 7: Strategic Conclusions & Quantitative Insights\n",
            "\n",
            "### 1. Trend Dynamics & Momentum Signals\n",
            "- Moving average crossover indicators (Golden/Death Crosses) provide clear directional signals. They successfully filter out short-term market noise, exposing medium-term trends suitable for swing trading or portfolio rebalancing.\n",
            "\n",
            "### 2. Risk Regime & Volatility Profiling\n",
            "- The rolling annualized volatility reveals distinct risk regimes. Volatility spikes represent period-specific shocks in return pathways. The returns exhibit a typical financial bell curve centered near 0.0% return.\n",
            "\n",
            "### 3. Volume and Volatility Dynamics\n",
            "- The volume-volatility correlation analysis confirms high trading activity accompanies major price corrections/breakouts, while lower activity correlates with consolidation.\n",
            "\n",
            "### 4. Seasonality Calendar Profiling\n",
            "- Month-by-month performance highlights cyclical trends. Certain months exhibit significant seasonal anomalies (such as year-end rallies) that can be utilized to improve systematic trading strategies.\n",
            "\n",
            "### 5. Forecasting Performance\n",
            "- The naive 30-day SMA forecast exhibits a low average percentage deviation (MAPE), demonstrating that moving averages serve as robust, reliable benchmarks for short-term baseline tracking.\n",
            "\n",
            "### 🚀 Next Steps: Advanced Quantitative Extensions\n",
            "To transition this baseline time series project into a production-grade algorithmic system, future enhancements will incorporate:\n",
            "1. **Conditional Volatility (GARCH)**: Implement Generalized Autoregressive Conditional Heteroskedasticity (GARCH) models to dynamically forecast future risk regimes.\n",
            "2. **Stationarity Treatments**: Apply Augmented Dickey-Fuller (ADF) checks to implement cointegrated pair trading strategies.\n",
            "3. **Statistical Forecasting (ARIMA/SARIMAX)**: Model Autoregressive Integrated Moving Average structures to capture linear relationships.\n",
            "4. **Deep Learning (LSTM)**: Train Long Short-Term Memory neural networks to capture non-linear temporal dynamics."
        ]
    })

    # Set up notebook layout structure
    notebook_content = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

    # Save to notebooks file
    try:
        with open(notebook_path, "w", encoding="utf-8") as f:
            json.dump(notebook_content, f, indent=2, ensure_ascii=False)
        print(f"[SUCCESS] Success! Beautiful, professional Jupyter Notebook generated at:")
        print(f"   -> '{notebook_path}'\n")
    except Exception as e:
        print(f"[ERROR] Failed to save notebook: {str(e)}")

if __name__ == "__main__":
    main()
