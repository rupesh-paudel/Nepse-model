"""NEPSE Smart Money & Floorsheet Broker Flow Features.

Extracts strictly causal institutional accumulation/distribution signals from
daily per-broker floorsheet aggregations:
- 5-day and 15-day rolling Net Whale Accumulation normalized by scrip turnover
  for canonical institutional brokers (e.g., Brokers 58, 42, 34 and top-10 cohort).
- Dynamically detected Top-5 Net Buyers accumulation share over 5D and 15D
  backward rolling windows (identifies stealth accumulation by any broker).
- Daily and 5D-smoothed Broker Concentration Ratio (``Top5_Buy_Vol / Top5_Sell_Vol``)
  distinguishing concentrated institutional buying from dispersed retail supply.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LEAD_WHALE_BROKERS: tuple[int, ...] = (58, 42, 34)
TOP_WHALE_BROKERS: tuple[int, ...] = (58, 42, 34, 49, 44, 38, 28, 17, 14, 32)
MAX_NEPSE_BROKER_ID: int = 90

BROKER_FLOW_FEATURE_COLUMNS: tuple[str, ...] = (
    "Whale_Net_Accum_5D",
    "Whale_Net_Accum_15D",
    "Lead_Whale_Net_Accum_5D",
    "Lead_Whale_Net_Accum_15D",
    "Top5_Dyn_Buyer_Accum_5D",
    "Top5_Dyn_Buyer_Accum_15D",
    "Broker_Concentration_Ratio",
    "Broker_Concentration_Ratio_5D",
    "Log_Broker_Conc_5D",
)


def _rolling_window_sum_2d(mat: np.ndarray, window: int) -> np.ndarray:
    """Compute strictly causal backward rolling sum along axis=0 for a 2D array."""
    csum = np.cumsum(mat, axis=0, dtype=np.float64)
    out = csum.copy()
    if len(mat) > window:
        out[window:] = csum[window:] - csum[:-window]
    return out


def _rolling_window_sum_1d(arr: np.ndarray, window: int) -> np.ndarray:
    """Compute strictly causal backward rolling sum for a 1D array."""
    csum = np.cumsum(arr, dtype=np.float64)
    out = csum.copy()
    if len(arr) > window:
        out[window:] = csum[window:] - csum[:-window]
    return out


def _top_k_row_sum(mat: np.ndarray, k: int, positive_only: bool = False) -> np.ndarray:
    """Sum the ``k`` largest values per row in a 2D array (vectorized)."""
    work = np.maximum(mat, 0.0) if positive_only else mat
    k_eff = min(k, work.shape[1])
    top_k = np.partition(work, work.shape[1] - k_eff, axis=1)[:, -k_eff:]
    return top_k.sum(axis=1)


def compute_broker_flow_features(
    equity_df: pd.DataFrame,
    daily_broker_df: pd.DataFrame,
    whale_brokers: tuple[int, ...] = TOP_WHALE_BROKERS,
    lead_whales: tuple[int, ...] = LEAD_WHALE_BROKERS,
) -> pd.DataFrame:
    """Compute strictly causal Smart Money floorsheet metrics aligned to ``equity_df``.

    Args:
        equity_df: Equity spine containing at least ``Date, Symbol, Turnover``.
        daily_broker_df: Pre-aggregated daily per-broker flows containing
            ``Date, Symbol, Broker_ID, Buy_Qty, Buy_Amount, Sell_Qty,
            Sell_Amount, Net_Amount``.
        whale_brokers: Institutional broker IDs tracked in the top-10 whale cohort.
        lead_whales: Lead smart-money brokers (default: Brokers 58, 42, 34).

    Returns:
        Copy of ``equity_df`` with ``BROKER_FLOW_FEATURE_COLUMNS`` and a
        categorical ``Smart_Money_Status`` column attached.
    """
    eq = equity_df.copy()
    eq["Date"] = pd.to_datetime(eq["Date"]).dt.normalize()
    eq["Symbol"] = eq["Symbol"].astype(str).str.strip().str.upper()
    eq = eq.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    bf = daily_broker_df.copy()
    bf["Date"] = pd.to_datetime(bf["Date"]).dt.normalize()
    bf["Symbol"] = bf["Symbol"].astype(str).str.strip().str.upper()

    n_brokers = MAX_NEPSE_BROKER_ID + 1  # Indices 0..90 (1..90 active)
    whale_idx = np.array([b for b in whale_brokers if 1 <= b <= MAX_NEPSE_BROKER_ID], dtype=np.int64)
    lead_idx = np.array([b for b in lead_whales if 1 <= b <= MAX_NEPSE_BROKER_ID], dtype=np.int64)
    eps = 1e-6

    bf_by_symbol = {sym: grp for sym, grp in bf.groupby("Symbol", sort=False)}
    feature_frames: list[pd.DataFrame] = []

    for symbol, sym_eq in eq.groupby("Symbol", sort=False):
        sym_eq = sym_eq.sort_values("Date")
        dates = sym_eq["Date"].to_numpy()
        n_days = len(dates)
        date_to_pos = {dt: pos for pos, dt in enumerate(dates)}

        buy_qty_mat = np.zeros((n_days, n_brokers), dtype=np.float64)
        sell_qty_mat = np.zeros((n_days, n_brokers), dtype=np.float64)
        net_amt_mat = np.zeros((n_days, n_brokers), dtype=np.float64)
        buy_amt_mat = np.zeros((n_days, n_brokers), dtype=np.float64)

        sym_bf = bf_by_symbol.get(symbol)
        if sym_bf is not None and not sym_bf.empty:
            row_pos = sym_bf["Date"].map(date_to_pos)
            valid = row_pos.notna()
            if valid.any():
                r_idx = row_pos.loc[valid].to_numpy(dtype=np.int64)
                b_idx = sym_bf.loc[valid, "Broker_ID"].to_numpy(dtype=np.int64)
                in_bounds = (b_idx >= 1) & (b_idx <= MAX_NEPSE_BROKER_ID)
                r_idx = r_idx[in_bounds]
                b_idx = b_idx[in_bounds]

                np.add.at(
                    buy_qty_mat,
                    (r_idx, b_idx),
                    sym_bf.loc[valid, "Buy_Qty"].to_numpy(dtype=np.float64)[in_bounds],
                )
                np.add.at(
                    sell_qty_mat,
                    (r_idx, b_idx),
                    sym_bf.loc[valid, "Sell_Qty"].to_numpy(dtype=np.float64)[in_bounds],
                )
                np.add.at(
                    net_amt_mat,
                    (r_idx, b_idx),
                    sym_bf.loc[valid, "Net_Amount"].to_numpy(dtype=np.float64)[in_bounds],
                )
                np.add.at(
                    buy_amt_mat,
                    (r_idx, b_idx),
                    sym_bf.loc[valid, "Buy_Amount"].to_numpy(dtype=np.float64)[in_bounds],
                )

        # Use floorsheet total traded amount (fallback to OHLCV Turnover when absent)
        fs_daily_turnover = buy_amt_mat.sum(axis=1)
        ohlcv_turnover = sym_eq["Turnover"].to_numpy(dtype=np.float64)
        daily_turnover = np.where(fs_daily_turnover > 0.0, fs_daily_turnover, ohlcv_turnover)

        roll5_turnover = _rolling_window_sum_1d(daily_turnover, 5)
        roll15_turnover = _rolling_window_sum_1d(daily_turnover, 15)

        # 1. Rolling 5D and 15D Net Amount matrices per broker (strictly causal)
        roll5_net = _rolling_window_sum_2d(net_amt_mat, 5)
        roll15_net = _rolling_window_sum_2d(net_amt_mat, 15)

        whale_net_5d = np.where(
            roll5_turnover > eps,
            roll5_net[:, whale_idx].sum(axis=1) / (roll5_turnover + eps),
            0.0,
        )
        whale_net_15d = np.where(
            roll15_turnover > eps,
            roll15_net[:, whale_idx].sum(axis=1) / (roll15_turnover + eps),
            0.0,
        )
        lead_whale_5d = np.where(
            roll5_turnover > eps,
            roll5_net[:, lead_idx].sum(axis=1) / (roll5_turnover + eps),
            0.0,
        )
        lead_whale_15d = np.where(
            roll15_turnover > eps,
            roll15_net[:, lead_idx].sum(axis=1) / (roll15_turnover + eps),
            0.0,
        )

        # 2. Dynamically detected Top-5 Net Buyers over 5D and 15D windows
        top5_dyn_5d = np.where(
            roll5_turnover > eps,
            _top_k_row_sum(roll5_net, k=5, positive_only=True) / (roll5_turnover + eps),
            0.0,
        )
        top5_dyn_15d = np.where(
            roll15_turnover > eps,
            _top_k_row_sum(roll15_net, k=5, positive_only=True) / (roll15_turnover + eps),
            0.0,
        )

        # 3. Broker Concentration Ratio: Top5_Buy_Vol / Top5_Sell_Vol (daily & 5D rolling)
        top5_buy_vol_1d = _top_k_row_sum(buy_qty_mat, k=5, positive_only=False)
        top5_sell_vol_1d = _top_k_row_sum(sell_qty_mat, k=5, positive_only=False)
        conc_1d = np.where(
            (top5_buy_vol_1d <= eps) & (top5_sell_vol_1d <= eps),
            1.0,
            top5_buy_vol_1d / (top5_sell_vol_1d + 1.0),
        ).clip(0.0, 10.0)

        roll5_buy_qty = _rolling_window_sum_2d(buy_qty_mat, 5)
        roll5_sell_qty = _rolling_window_sum_2d(sell_qty_mat, 5)
        top5_buy_vol_5d = _top_k_row_sum(roll5_buy_qty, k=5, positive_only=False)
        top5_sell_vol_5d = _top_k_row_sum(roll5_sell_qty, k=5, positive_only=False)
        conc_5d = np.where(
            (top5_buy_vol_5d <= eps) & (top5_sell_vol_5d <= eps),
            1.0,
            top5_buy_vol_5d / (top5_sell_vol_5d + 1.0),
        ).clip(0.0, 10.0)
        log_conc_5d = np.log1p(top5_buy_vol_5d) - np.log1p(top5_sell_vol_5d)

        # Human-readable Smart Money flow status for dashboard & signal cards
        status = np.where(
            (whale_net_5d >= 0.08) & (conc_5d >= 1.15),
            "ACCUMULATION",
            np.where(
                (whale_net_5d <= -0.08) & (conc_5d <= 0.87),
                "DISTRIBUTION",
                "NEUTRAL",
            ),
        )

        sym_out = pd.DataFrame(
            {
                "Date": sym_eq["Date"].to_numpy(),
                "Symbol": sym_eq["Symbol"].to_numpy(),
                "Whale_Net_Accum_5D": np.clip(whale_net_5d, -1.0, 1.0),
                "Whale_Net_Accum_15D": np.clip(whale_net_15d, -1.0, 1.0),
                "Lead_Whale_Net_Accum_5D": np.clip(lead_whale_5d, -1.0, 1.0),
                "Lead_Whale_Net_Accum_15D": np.clip(lead_whale_15d, -1.0, 1.0),
                "Top5_Dyn_Buyer_Accum_5D": np.clip(top5_dyn_5d, 0.0, 1.0),
                "Top5_Dyn_Buyer_Accum_15D": np.clip(top5_dyn_15d, 0.0, 1.0),
                "Broker_Concentration_Ratio": conc_1d,
                "Broker_Concentration_Ratio_5D": conc_5d,
                "Log_Broker_Conc_5D": log_conc_5d,
                "Smart_Money_Status": status,
            }
        )
        feature_frames.append(sym_out)

    flow_df = pd.concat(feature_frames, ignore_index=True)
    return eq.merge(flow_df, on=["Date", "Symbol"], how="left")
