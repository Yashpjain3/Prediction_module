"""
FEATURE ENGINEERING — translates raw price/macro series into the
feature matrix the model actually learns from.
"""
import numpy as np
import pandas as pd
from data_layer import FESTIVALS_2026


def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    # Edge case: a pure uptrend window gives loss==0 (not undefined) -> RSI=100.
    # A pure downtrend window gives gain==0 -> RSI=0. Only a genuine 0/0
    # (no price movement at all in the window) is left undefined.
    rs = gain / loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    out = out.where(loss != 0, 100.0)          # loss==0 & gain>0 -> RSI 100
    out = out.where(~((gain == 0) & (loss == 0)), 50.0)  # flat window -> neutral 50
    return out


def macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line, macd_line - signal_line


def bollinger_width(series, period=20, n_std=2):
    ma = series.rolling(period).mean()
    sd = series.rolling(period).std()
    upper, lower = ma + n_std * sd, ma - n_std * sd
    return (upper - lower) / ma


def festival_gaussian_feature(dates, festival_dates, sigma_days=12):
    """
    Builds a smooth Gaussian 'purchasing momentum' curve peaking on each
    festival date, decaying over ~sigma_days on either side.
    """
    dates = pd.DatetimeIndex(dates)
    score = np.zeros(len(dates))
    for fd in festival_dates:
        fd = pd.Timestamp(fd)
        # nearest yearly recurrence isn't modeled here (single-year demo);
        # in production, generate recurring dates via python-panchang/pyswisseph
        delta_days = (dates - fd).days.values.astype(float)
        score += np.exp(-0.5 * (delta_days / sigma_days) ** 2)
    return np.clip(score, 0, 1)


def price_elasticity_dampener(gold_price, ath_ref):
    """
    Dampens festival demand when price is near/above all-time-high
    territory, per the report's behavioral-shift finding: mass-market
    consumers substitute 22K -> 18K/silver when prices are extreme.
    Returns a multiplier in (0, 1].
    """
    ratio = gold_price / ath_ref
    # smooth dampening starting around 80% of ATH, severe by 100%+
    damp = 1 / (1 + np.exp(12 * (ratio - 0.90)))
    return np.clip(damp, 0.15, 1.0)


def _compute_core_features(df):
    """
    Single source of truth for the feature transform. Used by BOTH
    build_feature_matrix() (training) and build_live_features() (live
    inference) so the two can never silently drift apart -- previously
    this ~30-line block was copy-pasted in both functions, a train/serve
    skew risk: a fix made in one place and not the other would silently
    change what the model sees at inference vs. training time.

    df: DataFrame with columns [gold, silver, dxy, dgs10, vix, usdinr,
                                 news_sentiment, geopolitical_risk,
                                 fedfunds, cpi_yoy, emratio]
    Returns: feature DataFrame `out`, not yet dropna'd.
    """
    out = pd.DataFrame(index=df.index)

    for asset in ["gold", "silver"]:
        p = df[asset]
        out[f"{asset}_ret1"] = np.log(p / p.shift(1))
        out[f"{asset}_ret3"] = np.log(p / p.shift(3))
        out[f"{asset}_ret5"] = np.log(p / p.shift(5))
        out[f"{asset}_ret10"] = np.log(p / p.shift(10))
        out[f"{asset}_rsi14"] = rsi(p, 14)
        macd_line, macd_sig, macd_hist = macd(p)
        out[f"{asset}_macd_hist"] = macd_hist
        out[f"{asset}_bb_width"] = bollinger_width(p)
        out[f"{asset}_vol10"] = out[f"{asset}_ret1"].rolling(10).std()
        out[f"{asset}_zscore20"] = (p - p.rolling(20).mean()) / p.rolling(20).std()

    out["gold_silver_ratio"] = df["gold"] / df["silver"]
    out["gs_ratio_zscore"] = (
        (out["gold_silver_ratio"] - out["gold_silver_ratio"].rolling(60).mean())
        / out["gold_silver_ratio"].rolling(60).std()
    )

    out["dxy_level"] = df["dxy"]
    out["dxy_chg5"] = df["dxy"].pct_change(5)
    out["dgs10_level"] = df["dgs10"]
    out["dgs10_chg5"] = df["dgs10"].diff(5)
    out["vix_level"] = df["vix"]
    out["vix_chg5"] = df["vix"].pct_change(5)
    out["usdinr_level"] = df["usdinr"]
    out["usdinr_chg5"] = df["usdinr"].pct_change(5)

    out["news_sentiment"] = df["news_sentiment"]
    out["geopolitical_risk"] = df["geopolitical_risk"]

    # --- FRED macro baseline ---
    # Mixed-frequency handling: data_layer already forward-fills these to
    # daily cadence at their true (lagged) release schedule, so no
    # look-ahead bias is introduced here; we only derive momentum/level
    # features from the already-ffilled series.
    out["fedfunds_level"] = df["fedfunds"]
    out["fedfunds_chg20"] = df["fedfunds"].diff(20)  # ~1 FOMC cycle
    out["real_yield_10y"] = df["dgs10"] - df["cpi_yoy"]  # opportunity-cost proxy
    out["cpi_yoy_level"] = df["cpi_yoy"]
    out["cpi_yoy_chg60"] = df["cpi_yoy"].diff(60)
    out["emratio_level"] = df["emratio"]
    out["emratio_chg60"] = df["emratio"].diff(60)  # labor-market deterioration signal

    # --- Indian festival elasticity feature ---
    festival_score = festival_gaussian_feature(df.index, FESTIVALS_2026.values())
    ath_ref = df["gold"].cummax()  # running all-time-high proxy
    damp = price_elasticity_dampener(df["gold"], ath_ref)
    out["festival_demand_raw"] = festival_score
    out["festival_demand_elastic"] = festival_score * damp
    out["price_vs_ath_ratio"] = df["gold"] / ath_ref

    return out


def build_feature_matrix(df, horizon=1):
    """
    df: DataFrame with columns [gold, silver, dxy, dgs10, vix, usdinr,
                                 news_sentiment, geopolitical_risk]
    horizon: how many trading days ahead to predict (1 = next-day, the
        original design; 3 or 5 = multi-day forward return). Next-day
        direction on gold/silver is close to a pure random walk -- worth
        checking whether a slightly longer horizon (which smooths out
        one-day noise) gives the model more real signal to work with.
        Comparing horizons honestly, rather than only ever reporting
        horizon=1, is part of finding out whether this product's edge is
        real anywhere on the curve.
    Returns: feature matrix X, targets y_gold_ret, y_silver_ret (horizon-
             day-ahead log returns), plus the raw next-day levels for
             price-target regression.
    """
    out = _compute_core_features(df)

    # --- targets: N-day-ahead log return (regression) + direction (classification) ---
    y_gold_ret = np.log(df["gold"].shift(-horizon) / df["gold"])
    y_silver_ret = np.log(df["silver"].shift(-horizon) / df["silver"])
    y_gold_dir = (y_gold_ret > 0).astype(int)
    y_silver_dir = (y_silver_ret > 0).astype(int)

    valid = out.dropna().index.intersection(y_gold_ret.dropna().index)
    X = out.loc[valid]
    targets = pd.DataFrame({
        "y_gold_ret": y_gold_ret.loc[valid],
        "y_silver_ret": y_silver_ret.loc[valid],
        "y_gold_dir": y_gold_dir.loc[valid],
        "y_silver_dir": y_silver_dir.loc[valid],
        "gold_level": df["gold"].loc[valid],
        "silver_level": df["silver"].loc[valid],
    })
    return X, targets


def build_live_features(df):
    """
    IMPORTANT: build_feature_matrix() drops any row whose next-day target
    is unknown — which, by definition, is true for the MOST RECENT row
    (today), since tomorrow hasn't happened yet. That means X.iloc[-1]
    from build_feature_matrix() is NOT today's row and must never be used
    for live inference.

    This function rebuilds the identical feature transformations but
    only requires the INPUT features to be non-null (not the target),
    so the true most-recent row (today) survives and can be fed to the
    trained model to predict tomorrow.
    """
    out = _compute_core_features(df)
    return out.dropna()