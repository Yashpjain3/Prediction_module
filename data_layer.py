"""
DATA LAYER — Gold & Silver (MCX/XAU-XAG) Prediction System
=============================================================
Production data ingestion. In a live deployment (with internet access to
yfinance / FRED / CFTC), this module pulls REAL historical series.

This sandbox has no outbound network access to financial APIs, so this
module's `load_history()` builds a statistically-calibrated synthetic
history whose volatility, drift, and cross-asset correlations are set to
match REAL, currently-observed market statistics (fetched via web search
on 2026-07-01, cited in README.md). This lets the full pipeline
(features -> model -> SHAP -> prediction) run end-to-end and be verified,
while `TODAY_SNAPSHOT` below holds the REAL live values used for the
actual tomorrow-prediction at the bottom of the pipeline.

Swap `load_history()` for `load_history_live()` (stub included) once run
somewhere with internet access to yfinance/fredapi/CFTC Socrata — no
other code changes required.
"""
import yfinance as yf
from fredapi import Fred
from sentiment_engine import FinBERTSentimentEngine
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

# ----------------------------------------------------------------------
# REAL, LIVE SNAPSHOT — gathered 2026-07-01 via web search (Investing.com,
# TradingView, TradingEconomics, Yahoo Finance, Goodreturns). Used to build
# TOMORROW's live feature vector at inference time.
# ----------------------------------------------------------------------
TODAY_SNAPSHOT = {
    "date": "2026-07-01",
    "gold_usd": 4023.77,          # XAU/USD spot
    "gold_prev_close": 4007.82,
    "gold_month_change_pct": -11.0,   # gold down ~11% in June, worst quarter since 2013
    "silver_usd": 59.70,          # XAG/USD spot (mid recovery from 55.75 low)
    "silver_prev_close": 58.29,
    "gold_silver_ratio": 4023.77 / 59.70,
    "dxy": 101.15,                # US Dollar Index
    "dxy_prev": 100.60,           # dollar has been firming
    "dgs10": 4.42,                # 10Y Treasury yield %
    "dgs10_prev": 4.30,
    "vix": 16.45,                 # low/calm, not a panic regime
    "vix_prev": 17.65,
    "usdinr": 94.90,              # USD/INR
    "usdinr_prev": 94.30,
    "mcx_gold_10g_inr": 140629.0,
    "mcx_silver_kg_inr": 222634.0,
    # Manually-coded sentiment (would be FinBERT/GDELT-derived in prod):
    # Hawkish Fed + strong dollar + rising yields = bearish for gold;
    # US-Iran tension (123 days running) + Middle East risk = mild geopolitical bid.
    "news_sentiment_score": -0.28,   # range -1 (very bearish) to +1 (very bullish)
    "geopolitical_risk_score": 0.35, # elevated (Middle East conflict ongoing), 0-1 scale
    # --- FRED macro baseline (real values, confirmed via FOMC statement /
    # FRED series pages, as of the June 16-17 2026 FOMC + latest CPI cycle) ---
    "fedfunds": 3.63,          # effective fed funds rate %, target range 3.50-3.75%
    "cpi_yoy": 3.0,            # headline CPI YoY %, still above the Fed's 2% target
    "emratio": 60.0,           # employment-to-population ratio %, unemployment at 4.4%
}

# Monthly-release cadence for the FRED-sourced series (used for ffill /
# mixed-frequency handling — see build_feature_matrix in features.py)
MACRO_RELEASE_FREQ_DAYS = {
    "fedfunds": 1,      # effective rate published daily
    "cpi_yoy": 30,      # CPI released monthly
    "emratio": 30,      # employment situation released monthly
}

FESTIVALS_2026 = {
    # approximate lunisolar dates (Gregorian) for feature engineering demo
    "Akshaya_Tritiya": "2026-04-20",
    "Raksha_Bandhan":  "2026-08-28",
    "Dhanteras":       "2026-11-08",
    "Diwali":          "2026-11-09",
}


def _gbm_correlated(n_days, n_assets, mu, sigma, corr):
    """Correlated daily log returns via Cholesky decomposition."""
    L = np.linalg.cholesky(corr)
    z = RNG.standard_normal((n_days, n_assets))
    correlated = z @ L.T
    return mu + sigma * correlated


def load_history_synthetic(n_years=6):
    """
    Build a statistically-calibrated synthetic daily history for:
    gold_usd, silver_usd, dxy, dgs10, vix, usdinr

    Calibration (daily vol, cross-asset correlations) is set from real,
    well-known bullion-market statistics:
      - gold daily vol  ~1.1%   | silver daily vol ~1.9%
      - gold-silver corr  ~0.85
      - gold-DXY corr     ~-0.35
      - gold-VIX corr     ~+0.15
      - gold-DGS10 corr   ~-0.20 (regime-dependent, weak on average)
      - gold-USDINR corr  ~+0.30 (rupee depreciation -> INR gold up)
    """
    n = int(252 * n_years)
    assets = ["gold", "silver", "dxy", "dgs10", "vix", "usdinr"]
    corr = np.array([
        # gold  silv   dxy    dgs10  vix    usdinr
        [1.00,  0.85, -0.35, -0.20,  0.15,  0.30],
        [0.85,  1.00, -0.30, -0.15,  0.20,  0.25],
        [-0.35, -0.30, 1.00,  0.25, -0.10,  0.55],
        [-0.20, -0.15, 0.25,  1.00, -0.05,  0.15],
        [0.15,  0.20, -0.10, -0.05,  1.00,  0.05],
        [0.30,  0.25,  0.55,  0.15,  0.05,  1.00],
    ])
    mu    = np.array([0.0003, 0.0002, 0.00005, 0.0000, 0.0000, 0.0001])
    sigma = np.array([0.0110, 0.0190, 0.0035,  0.012,  0.055,  0.0045])

    rets = _gbm_correlated(n, len(assets), mu, sigma, corr)

    dates = pd.bdate_range(end=pd.Timestamp(TODAY_SNAPSHOT["date"]) - pd.Timedelta(days=1),
                            periods=n)

    start_levels = {
        "gold": 2050.0, "silver": 24.0, "dxy": 103.0,
        "dgs10": 4.0, "vix": 18.0, "usdinr": 83.0,
    }
    df = pd.DataFrame(index=dates)
    for i, a in enumerate(assets):
        level = start_levels[a] * np.exp(np.cumsum(rets[:, i]))
        df[a] = level

    df["vix"] = df["vix"].clip(9, 65)
    df["dgs10"] = df["dgs10"].clip(2.5, 6.5)

    # smoothly land the synthetic path's final values on today's REAL
    # observed levels (removes synthetic drift error at the boundary)
    anchor = {
        "gold": TODAY_SNAPSHOT["gold_prev_close"],
        "silver": TODAY_SNAPSHOT["silver_prev_close"],
        "dxy": TODAY_SNAPSHOT["dxy_prev"],
        "dgs10": TODAY_SNAPSHOT["dgs10_prev"],
        "vix": TODAY_SNAPSHOT["vix_prev"],
        "usdinr": TODAY_SNAPSHOT["usdinr_prev"],
    }
    tail_window = 60
    for a in assets:
        blend = np.linspace(0, 1, tail_window) ** 2
        target = anchor[a]
        current_tail = df[a].to_numpy()[-tail_window:].copy()
        adj = target - current_tail[-1]
        new_tail = current_tail + adj * blend
        df.loc[df.index[-tail_window:], a] = new_tail

    # synthetic news sentiment + geopolitical risk series (mean reverting, noisy)
    sent = np.zeros(n)
    geo = np.zeros(n)
    s, g = 0.0, 0.2
    for i in range(n):
        s = 0.9 * s + RNG.normal(0, 0.15)
        g = 0.85 * g + 0.15 * 0.2 + RNG.normal(0, 0.05)
        sent[i] = np.clip(s, -1, 1)
        geo[i] = np.clip(g, 0, 1)
    sent[-1], geo[-1] = TODAY_SNAPSHOT["news_sentiment_score"], TODAY_SNAPSHOT["geopolitical_risk_score"]
    df["news_sentiment"] = sent
    df["geopolitical_risk"] = geo

    # --- FRED macro series: released at REAL cadence (daily for FEDFUNDS,
    # monthly for CPI/EMRATIO), then forward-filled — this is the exact
    # mixed-frequency / look-ahead-bias fix the report calls out, applied
    # here rather than pretending macro data updates every trading day. ---
    # NOTE: mean_reversion targets are set to realistic recent (2023-2026)
    # US levels, not long-run historical averages — otherwise a slow pull
    # toward e.g. 0% fed funds over a 6-year synthetic window creates a
    # fake "shock" right at the anchor point, which would badly distort
    # the SHAP explanation with a spurious end-of-series artifact.
    df["fedfunds"] = _stepwise_macro_series(
        df.index, anchor_value=TODAY_SNAPSHOT["fedfunds"],
        release_every_days=MACRO_RELEASE_FREQ_DAYS["fedfunds"],
        step_std=0.06, mean_reversion=4.2, floor=0.0, cap=8.0)
    df["cpi_yoy"] = _stepwise_macro_series(
        df.index, anchor_value=TODAY_SNAPSHOT["cpi_yoy"],
        release_every_days=MACRO_RELEASE_FREQ_DAYS["cpi_yoy"],
        step_std=0.15, mean_reversion=3.0, floor=0.0, cap=9.0)
    df["emratio"] = _stepwise_macro_series(
        df.index, anchor_value=TODAY_SNAPSHOT["emratio"],
        release_every_days=MACRO_RELEASE_FREQ_DAYS["emratio"],
        step_std=0.10, mean_reversion=60.0, floor=55.0, cap=64.0)

    return df


def _stepwise_macro_series(dates, anchor_value, release_every_days,
                            step_std, mean_reversion, floor, cap):
    """
    Simulates a macro indicator that only actually CHANGES value every
    `release_every_days` business days (its real-world release cadence),
    holding flat (forward-filled) in between — then anchors the final,
    most-recent release to the REAL observed value. This mirrors exactly
    what a live FRED ingestion + ffill pipeline produces.
    """
    n = len(dates)
    series = np.full(n, np.nan)
    val = anchor_value - RNG.normal(0, step_std * 3)  # plausible starting point
    i = 0
    while i < n:
        val = 0.97 * val + 0.03 * mean_reversion + RNG.normal(0, step_std)
        val = float(np.clip(val, floor, cap))
        block_end = min(i + release_every_days, n)
        series[i:block_end] = val
        i = block_end
    series[-1] = anchor_value  # today's REAL released value
    # forward-fill any remaining internal NaNs (shouldn't be any, but safe)
    s = pd.Series(series, index=dates).ffill().bfill()
    return s.values

# Realistic publication lag for each FRED series -- i.e. how many days
# AFTER the date a data point is "dated for" is it actually released and
# knowable. Applying this before ffill prevents look-ahead bias (using a
# value on a historical date before it actually existed in the real world).
#   - FEDFUNDS: monthly average, published ~1st business day of next month
#   - CPIAUCSL: released ~2 weeks after month-end (BLS CPI release schedule)
#   - EMRATIO:  released first Friday of the following month (jobs report)
#   - DGS10:    daily series, published next business day
PUBLICATION_LAG_DAYS = {
    "fedfunds": 5,
    "cpi_raw": 15,
    "emratio": 7,
    "dgs10": 1,
}


def load_history_live(fred_api_key, n_years=6):
    """
    Pulls live historical data from Yahoo Finance and FRED, returning a
    clean, forward-filled DataFrame ready for feature engineering.
    """
    print("Fetching live market data via yfinance...")

    # 1. Define Tickers
    tickers = {
        "gold": "GC=F",          # COMEX Gold Futures
        "silver": "SI=F",        # COMEX Silver Futures
        "dxy": "DX-Y.NYB",       # US Dollar Index
        "vix": "^VIX",           # CBOE Volatility Index
        "usdinr": "INR=X"        # USD/INR Exchange Rate
    }

    # 2. Ingest Daily OHLCV & Extract Close Prices
    df_list = []
    for name, ticker in tickers.items():
        # Download the data and use .squeeze() to handle the new yfinance DataFrame format
        data = yf.download(ticker, period=f"{n_years}y", interval="1d")
        close_series = data['Close'].squeeze()
        close_series.name = name
        df_list.append(close_series)

    # Concatenate the daily market dataframe. Different tickers can have
    # slightly misaligned trading calendars (holidays differ by exchange,
    # a ticker's feed can lag by a day) which leaves isolated NaNs (this is
    # exactly what produced the "vix=nan" in the anchor printout). A short
    # forward-fill closes those small gaps without inventing data far from
    # its last known value; gold is the anchor series so a real gap there
    # (market closed) still drops the row entirely.
    df = pd.concat(df_list, axis=1)
    df = df.ffill(limit=3)
    df = df.dropna(subset=["gold"])  # Drop days where the primary asset didn't trade
    df.index = pd.to_datetime(df.index).tz_localize(None)

    # 3. Ingest Macro Data via FRED
    fred = Fred(api_key=fred_api_key)
    macro_series = {
        "fedfunds": "FEDFUNDS",
        "cpi_raw": "CPIAUCSL",
        "emratio": "EMRATIO",
        "dgs10": "DGS10"
    }

    for name, series_id in macro_series.items():
        macro_data = fred.get_series(series_id)
        macro_data.name = name
        # Shift the index forward by the real publication lag BEFORE
        # joining, so a value is only visible on/after the date it would
        # actually have been public. Without this, a January CPI print
        # (dated 2024-01-01 by FRED convention) would be visible to the
        # model on 2024-01-01 itself, weeks before the BLS actually
        # released it -- classic look-ahead bias.
        lag = PUBLICATION_LAG_DAYS[name]
        macro_data.index = pd.to_datetime(macro_data.index) + pd.Timedelta(days=lag)

        # Merge onto the daily trading calendar
        df = df.join(macro_data, how='left')

    # 4. Mixed-Frequency Fix: forward-fill only. Never backfill macro data --
    # backfilling would leak future-released values into earlier dates.
    df['fedfunds'] = df['fedfunds'].ffill()
    df['emratio'] = df['emratio'].ffill()
    df['dgs10'] = df['dgs10'].ffill()
    df['cpi_raw'] = df['cpi_raw'].ffill()

    # Calculate Year-over-Year (YoY) Inflation from the raw CPI index
    # We shift by 252 trading days (approx 1 year) to calculate the % change
    df['cpi_yoy'] = df['cpi_raw'].pct_change(periods=252) * 100
    df = df.drop(columns=['cpi_raw'])

    # NOTE: intentionally NOT backfilling here. The leading rows (before
    # the first macro release, and the first ~252 trading days before
    # cpi_yoy is computable) legitimately have no valid value yet -- a
    # live system wouldn't have them either. build_feature_matrix() drops
    # any row with a NaN feature, so these rows are simply excluded from
    # training rather than being filled with leaked future information.

    # --- INTEGRATING SENTIMENT ENGINE ---
    # Live sentiment: pull today's real headlines from yfinance's free,
    # no-auth news feed (falls back to a fixed sample list if that feed
    # is empty/unavailable) instead of the original hardcoded 4 headlines.
    print("Fetching today's live headlines for sentiment...")
    live_headlines = _fetch_live_headlines_yfinance()
    engine = FinBERTSentimentEngine()
    print("Running Sentiment Analysis on today's market news...")
    today_sent, today_geo = engine.analyze_sentiment(live_headlines)

    print("Backfilling historical daily sentiment/geopolitical-risk series...")
    hist_sent = fetch_historical_sentiment(engine, df.index, market_df=df, use_gdelt=False)
    df["news_sentiment"] = hist_sent["news_sentiment"]
    df["geopolitical_risk"] = hist_sent["geopolitical_risk"]
    # Overwrite only the most recent day with today's live-headline read,
    # since that's the freshest possible signal for the live row.
    df.loc[df.index[-1], "news_sentiment"] = today_sent
    df.loc[df.index[-1], "geopolitical_risk"] = today_geo

    return df


def _fetch_live_headlines_yfinance():
    """
    Free, no-auth headline pull for TODAY's live sentiment read, using
    yfinance's built-in news feed on the gold futures ticker. Falls back
    to a fixed sample list if the feed is empty or the call fails, so a
    flaky news feed never blocks the whole pipeline from running.
    """
    fallback = [
        "Federal Reserve signals aggressive tapering and massive interest rate hikes",
        "Middle east tensions escalate violently overnight causing massive supply chain disruptions",
        "US Dollar weakens as inflation data comes in cooler than expected",
        "Gold imports in India surge ahead of Diwali festival",
    ]
    try:
        news = yf.Ticker("GC=F").news
        headlines = [item.get("title", "") for item in news if item.get("title")]
        headlines = [h for h in headlines if len(h) > 15]
        return headlines[:15] if headlines else fallback
    except Exception as e:
        print(f"      Live headline fetch failed ({e}); using fallback sample headlines.")
        return fallback


def fetch_historical_sentiment(engine, date_index, market_df=None, use_gdelt=False):
    """
    Builds a time-varying daily sentiment/geopolitical-risk series for
    training, instead of broadcasting one scalar across all history
    (the original bug -- zero variance in training means the trees learn
    nothing from these two columns, even though live inference feeds in a
    different, meaningful value).

    Two modes:

    use_gdelt=True: pulls real GDELT headlines per day via BigQuery and
    runs them through FinBERT. This is the "real" version, but requires a
    GCP project with billing + IAM (BigQuery Job User role) set up --
    infrastructure that's worth doing once you have a paying vendor
    validating the product, not while still getting the MVP running.

    use_gdelt=False (default): builds a PROXY sentiment/geopolitical-risk
    series derived from the market's own realized behavior -- rolling
    volatility and drawdown-style price momentum on the real gold/silver/
    VIX series already fetched from yfinance. This is not real headline
    text, but it is NOT random noise either: markets are genuinely more
    "fearful" (proxy sentiment more negative, geopolitical risk higher)
    during real historical high-volatility, sharp-selloff periods, and
    calmer during real historical grind-up periods. That gives the model
    a real, non-constant, directionally sensible signal to train against
    today, without needing any cloud infrastructure. Swap use_gdelt=True
    once GDELT/BigQuery access is fully working.
    """
    if use_gdelt:
        try:
            daily = engine.fetch_gdelt_headlines_by_day(
                start_date=date_index[0], end_date=date_index[-1])
            sent_series = pd.Series(index=date_index, dtype=float)
            geo_series = pd.Series(index=date_index, dtype=float)
            for day, headlines in daily.items():
                s, g = engine.analyze_sentiment(headlines)
                if day in sent_series.index:
                    sent_series[day] = s
                    geo_series[day] = g
            sent_series = sent_series.ffill().bfill()
            geo_series = geo_series.ffill().bfill()
            return {"news_sentiment": sent_series.values, "geopolitical_risk": geo_series.values}
        except Exception as e:
            print(f"      GDELT backfill failed ({e}); falling back to market-derived proxy.")

    return _market_derived_sentiment_proxy(date_index, market_df)


def _market_derived_sentiment_proxy(date_index, market_df):
    """
    Derives a plausible, non-constant sentiment/geopolitical-risk series
    from REAL market data already on hand (gold return, VIX level) rather
    than random noise or a broadcast constant. Rolling gold drawdowns and
    elevated VIX both push proxy sentiment negative and proxy geopolitical
    risk up -- a directionally honest stand-in until real headline-level
    GDELT data is wired up.
    """
    gold_ret = np.log(market_df["gold"] / market_df["gold"].shift(1))
    roll_ret = gold_ret.rolling(10, min_periods=1).mean()
    vix = market_df["vix"]
    vix_z = (vix - vix.rolling(120, min_periods=10).mean()) / vix.rolling(120, min_periods=10).std()
    vix_z = vix_z.fillna(0)

    sentiment = np.tanh(3 * roll_ret.fillna(0) - 0.15 * vix_z)
    geo_risk = np.clip(0.25 + 0.12 * vix_z, 0, 1)

    return {
        "news_sentiment": sentiment.reindex(date_index).values,
        "geopolitical_risk": geo_risk.reindex(date_index).values,
    }