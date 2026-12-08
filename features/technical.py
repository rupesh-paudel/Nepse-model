"""Causal Technical, Volatility & Volume Microstructure Features for NEPSE.

All indicators are computed strictly per-symbol in chronological order using
corporate-action-adjusted prices (``Adj_Open``, ``Adj_High``, ``Adj_Low``,
``Adj_Close``, ``Adj_Volume``) with zero future look-ahead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TECHNICAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "Ret_1D",
    "Ret_5D",
    "Ret_10D",
    "Ret_20D",
    "Realized_Vol_20D",
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Hist",
    "MACD_Hist_Norm",
    "BB_Width_20",
    "BB_Pos_20",
    "Norm_ATR_14",
    "OBV_Slope_5",
    "OBV_Slope_10",
    "Volume_Shock_Ratio",
    "Close_To_SMA20_Ratio",
    "Close_To_SMA50_Ratio",
)


def _compute_symbol_technical(group: pd.DataFrame) -> pd.DataFrame:
    """Compute all technical & volatility features for a single sorted symbol."""
    g = group.sort_values("Date").copy()

    close = g["Adj_Close"].astype(np.float64)
    high = g["Adj_High"].astype(np.float64)
    low = g["Adj_Low"].astype(np.float64)
    vol = g["Adj_Volume"].astype(np.float64)
    eps = 1e-9

    # 1. Backward Returns & 20-Day Realized Volatility
    ret_1d = close.pct_change(1)
    g["Ret_1D"] = ret_1d
    g["Ret_5D"] = close.pct_change(5)
    g["Ret_10D"] = close.pct_change(10)
    g["Ret_20D"] = close.pct_change(20)
    g["Realized_Vol_20D"] = ret_1d.rolling(20, min_periods=5).std(ddof=0) * np.sqrt(250.0)

    # 2. Wilder's RSI (14) — exact exponential smoothing alpha = 1/14
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / (avg_loss + eps)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When both avg_gain and avg_loss are zero (flat bar streak), RSI is neutral 50
    both_zero = (avg_gain <= eps) & (avg_loss <= eps)
    g["RSI_14"] = np.where(both_zero, 50.0, rsi).clip(0.0, 100.0)

    # 3. MACD (12, 26, 9) + Price-Normalized Histogram
    ema_12 = close.ewm(span=12, adjust=False, min_periods=1).mean()
    ema_26 = close.ewm(span=26, adjust=False, min_periods=1).mean()
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False, min_periods=1).mean()
    macd_hist = macd - macd_signal
    g["MACD"] = macd
    g["MACD_Signal"] = macd_signal
    g["MACD_Hist"] = macd_hist
    g["MACD_Hist_Norm"] = macd_hist / (close + eps)

    # 4. Bollinger Bands (20, 2 sigma): Width & %B Position
    sma_20 = close.rolling(20, min_periods=5).mean()
    std_20 = close.rolling(20, min_periods=5).std(ddof=0)
    bb_upper = sma_20 + 2.0 * std_20
    bb_lower = sma_20 - 2.0 * std_20
    g["BB_Width_20"] = (bb_upper - bb_lower) / (sma_20 + eps)
    g["BB_Pos_20"] = np.where(
        (bb_upper - bb_lower) > eps,
        (close - bb_lower) / (bb_upper - bb_lower),
        0.5,
    )

    sma_50 = close.rolling(50, min_periods=10).mean()
    g["Close_To_SMA20_Ratio"] = (close / (sma_20 + eps)) - 1.0
    g["Close_To_SMA50_Ratio"] = (close / (sma_50 + eps)) - 1.0

    # 5. Normalized Wilder ATR (14): ATR_14 / Adj_Close
    prev_close = close.shift(1)
    tr_components = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    )
    true_range = tr_components.max(axis=1)
    atr_14 = true_range.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    g["Norm_ATR_14"] = atr_14 / (close + eps)

    # 6. On-Balance Volume (OBV) & Scale-Invariant OLS Slopes (5D, 10D)
    direction = np.sign(delta.fillna(0.0))
    obv = (direction * vol).cumsum()
    sma_vol_20 = vol.rolling(20, min_periods=5).mean()
    vol_scale = sma_vol_20.replace(0.0, np.nan).ffill().fillna(1.0)

    # Exact closed-form rolling OLS slope over window W:
    # slope = cov(x, y) / var(x) where x = 0..W-1
    g["OBV_Slope_5"] = _rolling_ols_slope(obv, window=5) / (vol_scale + eps)
    g["OBV_Slope_10"] = _rolling_ols_slope(obv, window=10) / (vol_scale + eps)

    # 7. Volume Shock Ratio: Volume_t / SMA_20(Volume)
    g["Volume_Shock_Ratio"] = np.where(
        sma_vol_20 > eps,
        vol / (sma_vol_20 + eps),
        0.0,
    ).clip(0.0, 25.0)

    return g


def _rolling_ols_slope(series: pd.Series, window: int) -> pd.Series:
    """Compute exact causal rolling OLS slope of ``series`` over ``window`` bars."""
    x = np.arange(window, dtype=np.float64)
    x_centered = x - x.mean()
    denom = float(np.dot(x_centered, x_centered))
    weights = x_centered / denom

    vals = series.to_numpy(dtype=np.float64)
    n = len(vals)
    slopes = np.full(n, np.nan, dtype=np.float64)
    if n >= window:
        # Vectorized sliding dot product (100% backward-looking: window ends at index i)
        windows = np.lib.stride_tricks.sliding_window_view(vals, window_shape=window)
        slopes[window - 1 :] = windows @ weights
    return pd.Series(slopes, index=series.index, dtype=np.float64)


def compute_technical_features(ohlcv_adjusted_df: pd.DataFrame) -> pd.DataFrame:
    """Attach NEPSE technical, volatility, and volume shock features per scrip.

    Args:
        ohlcv_adjusted_df: Corporate-action-adjusted equity OHLCV DataFrame.

    Returns:
        DataFrame sorted by ``(Symbol, Date)`` with ``TECHNICAL_FEATURE_COLUMNS``.
    """
    required = {"Date", "Symbol", "Adj_Open", "Adj_High", "Adj_Low", "Adj_Close", "Adj_Volume"}
    missing = required - set(ohlcv_adjusted_df.columns)
    if missing:
        raise ValueError(f"ohlcv_adjusted_df missing required columns: {sorted(missing)}")

    df = ohlcv_adjusted_df.copy()
    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
    df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    parts = [_compute_symbol_technical(grp) for _, grp in df.groupby("Symbol", sort=False)]
    return pd.concat(parts, ignore_index=True)
