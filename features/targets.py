"""Forward 5-Day Directional Target & Volatility Range Generator for NEPSE.

Computes forward-looking ML supervision targets strictly in ``Target_*``
columns so they remain cleanly isolated from causal input features. Rows that
fail NEPSE liquidity / circuit-lock filters are explicitly masked out from
training (``Target_Class = NaN``, ``Is_Trainable_Row = False``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config.nepse_constants import (
    BEARISH_THRESHOLD,
    BULLISH_THRESHOLD,
    FORWARD_RETURN_HORIZON_DAYS,
    SignalDirection,
)
from config.nepse_rules import vectorized_stock_circuit_limit_pct

TARGET_COLUMNS: tuple[str, ...] = (
    "Target_Fwd_5D_Return",
    "Target_Fwd_5D_High_Ret",
    "Target_Fwd_5D_Low_Ret",
    "Target_Fwd_5D_Vol",
    "Target_Class",
    "Target_Label",
    "Is_Trainable_Row",
)

CLASS_ID_TO_LABEL: dict[int, str] = {
    0: SignalDirection.BEARISH.value,
    1: SignalDirection.NEUTRAL.value,
    2: SignalDirection.BULLISH.value,
}


def generate_forward_targets(
    feature_df: pd.DataFrame,
    horizon_days: int = FORWARD_RETURN_HORIZON_DAYS,
    bullish_threshold: float = BULLISH_THRESHOLD,
    bearish_threshold: float = BEARISH_THRESHOLD,
    min_liquidity_score: float = 40.0,
) -> pd.DataFrame:
    """Compute 5-trading-day forward directional targets and expected volatility range.

    Target classes on ``Adj_Close``:
    - ``2`` (``BULLISH``): forward return > ``+3.0%``
    - ``1`` (``NEUTRAL``): ``-3.0%`` <= forward return <= ``+3.0%``
    - ``0`` (``BEARISH``): forward return < ``-3.0%``

    Illiquid or circuit-locked rows (``Liquidity_Score < min_liquidity_score``
    or ``Passes_Liquidity_Filter == False``) are masked to ``NaN`` so models
    never train on untradeable NEPSE micro-caps.

    Args:
        feature_df: Feature DataFrame containing ``Date, Symbol, Adj_Close,
            Adj_High, Adj_Low, Liquidity_Score, Passes_Liquidity_Filter``.
        horizon_days: Forward trading-day horizon (default 5).
        bullish_threshold: Bullish return threshold (default ``+0.03``).
        bearish_threshold: Bearish return threshold (default ``-0.03``).
        min_liquidity_score: Minimum 0–100 liquidity score required to label a row.

    Returns:
        Copy of ``feature_df`` with ``TARGET_COLUMNS`` appended.
    """
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1")
    if bearish_threshold >= bullish_threshold:
        raise ValueError("bearish_threshold must be strictly less than bullish_threshold")

    df = feature_df.copy()
    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
    df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    parts: list[pd.DataFrame] = []
    for _, grp in df.groupby("Symbol", sort=False):
        g = grp.sort_values("Date").copy()
        close = g["Adj_Close"].astype(np.float64)
        high = g["Adj_High"].astype(np.float64)
        low = g["Adj_Low"].astype(np.float64)

        # Forward h-day return on corporate-action-adjusted Close
        fwd_close = close.shift(-horizon_days)
        fwd_ret = (fwd_close / close) - 1.0

        # Active regime compounded h-day circuit bounds
        daily_lim = vectorized_stock_circuit_limit_pct(g["Date"]) / 100.0
        max_up = np.power(1.0 + daily_lim, horizon_days) - 1.0
        max_dn = np.power(1.0 - daily_lim, horizon_days) - 1.0
        fwd_ret_clipped = np.clip(fwd_ret.to_numpy(dtype=np.float64), max_dn, max_up)

        # Forward h-day high/low excursion & realized daily volatility (strictly t+1..t+h)
        fwd_high_vals = np.full(len(g), np.nan, dtype=np.float64)
        fwd_low_vals = np.full(len(g), np.nan, dtype=np.float64)
        fwd_vol_vals = np.full(len(g), np.nan, dtype=np.float64)

        close_arr = close.to_numpy(dtype=np.float64)
        high_arr = high.to_numpy(dtype=np.float64)
        low_arr = low.to_numpy(dtype=np.float64)
        ret_1d_arr = close.pct_change(1).to_numpy(dtype=np.float64)

        n = len(g)
        if n > horizon_days:
            # Sliding forward windows [i+1 .. i+h]
            high_win = np.lib.stride_tricks.sliding_window_view(high_arr[1:], horizon_days)
            low_win = np.lib.stride_tricks.sliding_window_view(low_arr[1:], horizon_days)
            ret_win = np.lib.stride_tricks.sliding_window_view(ret_1d_arr[1:], horizon_days)

            valid_n = n - horizon_days
            fwd_high_vals[:valid_n] = np.clip(
                (high_win.max(axis=1) / close_arr[:valid_n]) - 1.0,
                max_dn[:valid_n],
                max_up[:valid_n],
            )
            fwd_low_vals[:valid_n] = np.clip(
                (low_win.min(axis=1) / close_arr[:valid_n]) - 1.0,
                max_dn[:valid_n],
                max_up[:valid_n],
            )
            fwd_vol_vals[:valid_n] = np.nanstd(ret_win, axis=1) * np.sqrt(float(horizon_days))

        g["Target_Fwd_5D_Return"] = fwd_ret_clipped
        g["Target_Fwd_5D_High_Ret"] = fwd_high_vals
        g["Target_Fwd_5D_Low_Ret"] = fwd_low_vals
        g["Target_Fwd_5D_Vol"] = fwd_vol_vals

        # Liquidity & tradeability mask
        liq_ok = pd.Series(True, index=g.index)
        if "Liquidity_Score" in g.columns:
            liq_ok &= g["Liquidity_Score"].fillna(0.0) >= min_liquidity_score
        if "Passes_Liquidity_Filter" in g.columns:
            liq_ok &= g["Passes_Liquidity_Filter"].fillna(False).astype(bool)

        has_target = g["Target_Fwd_5D_Return"].notna()
        trainable = has_target & liq_ok

        target_class = np.full(len(g), np.nan, dtype=np.float64)
        ret_vals = g["Target_Fwd_5D_Return"].to_numpy(dtype=np.float64)
        trainable_arr = trainable.to_numpy(dtype=bool)

        bull_mask = trainable_arr & (ret_vals > bullish_threshold)
        bear_mask = trainable_arr & (ret_vals < bearish_threshold)
        neut_mask = trainable_arr & (~bull_mask) & (~bear_mask)

        target_class[bear_mask] = 0.0
        target_class[neut_mask] = 1.0
        target_class[bull_mask] = 2.0

        target_label = np.full(len(g), None, dtype=object)
        target_label[bear_mask] = SignalDirection.BEARISH.value
        target_label[neut_mask] = SignalDirection.NEUTRAL.value
        target_label[bull_mask] = SignalDirection.BULLISH.value

        g["Target_Class"] = target_class
        g["Target_Label"] = target_label
        g["Is_Trainable_Row"] = trainable_arr
        parts.append(g)

    return pd.concat(parts, ignore_index=True)
