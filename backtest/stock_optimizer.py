"""Per-Stock NEPSE Parameter Optimizer & Plain-English Everyday Investor Engine.

Acts as a seasoned NEPSE analyst by calibrating stock-specific trading parameters
strictly on historical out-of-fold predictions and adjusted OHLCV data under full
NEPSE microstructure friction (CDSC T+2 settlement, date-aware circuit locks,
whole-trade SEBON brokerage slabs, 0.015% SEBON fee, Rs. 25 DP charge, and CGT).

Outputs:
- ``data/processed/stock_optimal_params.json``: Persisted per-stock optimal
  parameters, historical track record, risk level, and recommended allocation.
- Plain-English investor guidance helpers (no ML/quant jargon) and exact NPR
  position & fee calculator for everyday NEPSE investors.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtest.costs import InvestorType, compute_buy_costs, compute_sell_costs
from config.nepse_constants import CIRCUIT_LOCK_TOLERANCE, SETTLEMENT_DAYS_T_PLUS
from config.nepse_rules import get_stock_circuit_limit
from config.settings import Settings, get_settings
from data_pipeline.database import ParquetStore


# ------------------------------------------------------------------------------
# Plain-English Sector & Feature Translations (Zero Quant Jargon)
# ------------------------------------------------------------------------------

FRIENDLY_SECTOR_NAMES: dict[str, str] = {
    "BANKING": "Commercial Bank",
    "HYDROPOWER": "Hydropower",
    "LIFEINSU": "Life Insurance",
    "NONLIFEINSU": "Non-Life Insurance",
    "MICROFINANCE": "Microfinance",
    "MANUFAC": "Manufacturing",
    "HOTELS": "Hotel & Tourism",
    "INVESTMENT": "Investment",
    "DEVBANK": "Development Bank",
    "FINANCE": "Finance",
    "TRADING": "Trading",
    "OTHERS": "Others",
}


def friendly_sector_name(sector_code: str) -> str:
    """Convert raw NEPSE sector code to a human-readable sector name."""
    key = str(sector_code).strip().upper()
    return FRIENDLY_SECTOR_NAMES.get(key, key.title())


_SHAP_PLAIN_ENGLISH: dict[str, tuple[str, str]] = {
    # (positive impact text, negative impact text)
    "Whale_Net_Accum_15D": (
        "Major brokers have been steadily buying this stock over the past 3 weeks",
        "Major brokers have been quietly selling this stock over the past 3 weeks",
    ),
    "Whale_Net_Accum_5D": (
        "Strong buying activity from large brokers this week",
        "Noticeable selling by large brokers this week",
    ),
    "Lead_Whale_Net_Accum_15D": (
        "Top institutional brokers are accumulating shares consistently",
        "Top institutional brokers have been reducing their holdings",
    ),
    "Lead_Whale_Net_Accum_5D": (
        "Leading brokers stepped up buying in recent sessions",
        "Leading brokers trimmed positions in recent sessions",
    ),
    "Top5_Dyn_Buyer_Accum_15D": (
        "Top active buyers are heavily supporting the price",
        "Buying support from top active brokers is fading",
    ),
    "Top5_Dyn_Buyer_Accum_5D": (
        "Short-term buying is concentrated among strong buyers",
        "Short-term selling pressure outweighs buyer demand",
    ),
    "Broker_Concentration_Ratio": (
        "Focused accumulation by a few confident buyers",
        "Scattered buying while selling is concentrated",
    ),
    "Broker_Concentration_Ratio_5D": (
        "Focused accumulation by key brokers over the last 5 days",
        "Selling pressure is concentrated among active brokers",
    ),
    "Log_Broker_Conc_5D": (
        "Healthy buyer concentration in recent floorsheet trades",
        "Weak buyer concentration in recent floorsheet trades",
    ),
    "NRB_Base_Rate_Delta": (
        "Falling Nepal Rastra Bank (NRB) interest rates support higher stock prices",
        "Tightening NRB interest rate trend is creating pressure on stocks",
    ),
    "NRB_CD_Ratio_Delta": (
        "Improving bank liquidity (NRB CD ratio) is supportive for NEPSE",
        "Tighter banking liquidity (NRB CD ratio) is weighing on demand",
    ),
    "NRB_Interbank_Delta": (
        "Easier interbank liquidity is helping market sentiment",
        "Rising interbank rates signal tighter cash in the market",
    ),
    "NRB_Interbank_Rate": (
        "Current NRB interbank rate environment is supportive",
        "Current NRB interbank rate level is a headwind",
    ),
    "NRB_CD_Ratio": (
        "Banking sector loan-to-deposit liquidity looks comfortable",
        "Banking sector liquidity looks stretched",
    ),
    "NRB_Base_Rate": (
        "Bank lending rates are favorable for equity investors",
        "Elevated bank lending rates make fixed deposits compete with stocks",
    ),
    "BFI_x_CD_Ratio": (
        "Banking liquidity conditions favor financial stocks right now",
        "Banking liquidity tightness is pressuring financial stocks",
    ),
    "BFI_x_Interbank_Delta": (
        "Short-term bank funding costs are moving in favor of financial stocks",
        "Short-term bank funding costs are putting pressure on financial stocks",
    ),
    "Norm_ATR_14": (
        "Daily price swings are calm and well-behaved",
        "Price swings have been unusually jumpy lately",
    ),
    "Realized_Vol_20D": (
        "Price stability over the past month supports steady gains",
        "High recent price volatility increases short-term risk",
    ),
    "RSI_14": (
        "Price momentum is healthy without being overheated",
        "Price momentum looks stretched or weak right now",
    ),
    "MACD": (
        "Short-term price trend is turning upward",
        "Short-term price trend is losing upward strength",
    ),
    "MACD_Signal": (
        "Medium-term trend momentum is positive",
        "Medium-term trend momentum is pointing down",
    ),
    "MACD_Hist": (
        "Upward trend momentum is accelerating",
        "Downward trend momentum is picking up",
    ),
    "MACD_Hist_Norm": (
        "Upward momentum is strengthening relative to recent moves",
        "Trend momentum is weakening relative to recent moves",
    ),
    "OBV_Slope_5": (
        "Trading volume is rising on up-days (strong demand)",
        "Trading volume is heavier on down-days (selling pressure)",
    ),
    "OBV_Slope_10": (
        "Sustained buying volume over the past two weeks",
        "Sustained selling volume over the past two weeks",
    ),
    "Volume_Shock_Ratio": (
        "Fresh surge in trading volume shows strong investor interest",
        "Unusual volume spike suggests caution or profit-booking",
    ),
    "Close_To_SMA20_Ratio": (
        "Price is trading cleanly relative to its 1-month average",
        "Price is extended or lagging below its 1-month average",
    ),
    "Close_To_SMA50_Ratio": (
        "Stock holds a constructive position vs. its 2-month trend",
        "Stock is struggling below its 2-month trend",
    ),
    "RS_Sector_5D": (
        "Outperforming other stocks in its own sector this week",
        "Lagging behind other stocks in its own sector this week",
    ),
    "RS_Sector_20D": (
        "A top performer within its sector over the past month",
        "Underperforming its sector peers over the past month",
    ),
    "RS_NEPSE_5D": (
        "Holding up stronger than the overall NEPSE index this week",
        "Weaker than the overall NEPSE index this week",
    ),
    "RS_NEPSE_20D": (
        "Beating the broader NEPSE index over the past month",
        "Trailing the broader NEPSE index over the past month",
    ),
    "Sector_RS_NEPSE_5D": (
        "Its sector is currently attracting strong investor rotation",
        "Investors are rotating money away from this sector",
    ),
    "Sector_RS_NEPSE_20D": (
        "Its sector has been leading the NEPSE market this month",
        "Its sector has been lagging the NEPSE market this month",
    ),
    "Days_To_Ashadh_End": (
        "Seasonal Nepal fiscal-year (Ashadh) liquidity pattern is favorable",
        "Ashadh fiscal year-end cash crunch seasonality calls for caution",
    ),
    "Is_Ashadh_Squeeze": (
        "Seasonal liquidity timing is supportive",
        "Ashadh end-of-year liquidity squeeze typically weighs on prices",
    ),
    "Days_To_Quarterly_Deadline": (
        "Upcoming quarterly financial report window is acting as a catalyst",
        "Caution ahead of upcoming quarterly financial reports",
    ),
    "Is_Quarterly_Report_Window": (
        "Quarterly earnings season is supporting buying interest",
        "Quarterly earnings season uncertainty is adding caution",
    ),
    "Is_Dashain_Tihar_Window": (
        "Festival season trading pattern is supportive",
        "Festival season cash withdrawals can slow market momentum",
    ),
    "Fund_Paid_Up_Capital_Cr": (
        "Company share supply (paid-up capital) fits steady price movement",
        "Large share supply makes fast price rallies harder",
    ),
    "Fund_EPS": (
        "Strong company earnings per share (EPS) back the stock",
        "Modest earnings per share limit upside enthusiasm",
    ),
    "Live_PE_Ratio": (
        "Share price looks reasonably valued compared to company earnings",
        "Share price looks expensive relative to company earnings",
    ),
    "Live_PB_Ratio": (
        "Share price is attractive relative to company net worth (book value)",
        "Share price trades at a steep premium to book value",
    ),
    "Fund_NPL_Pct": (
        "Healthy bank loan quality (low bad-loan ratio)",
        "Higher bad-loan ratio (NPL) is a watchpoint for this bank/microfinance",
    ),
    "Liquidity_Score": (
        "High daily trading volume makes it easy to buy and sell",
        "Lower daily trading volume makes exiting positions harder",
    ),
    "Ret_1D": (
        "Recent daily price action is constructive",
        "Recent daily pullback suggests waiting for stability",
    ),
    "Ret_5D": (
        "Positive 1-week price momentum",
        "Weak 1-week price trend",
    ),
    "Ret_20D": (
        "Healthy 1-month upward trend",
        "1-month downward trend needs to stabilize first",
    ),
}


def translate_shap_driver(feature: str, impact: str) -> str:
    """Translate an internal model feature + impact direction to plain English."""
    is_pos = str(impact).upper() == "POSITIVE"
    if feature in _SHAP_PLAIN_ENGLISH:
        return _SHAP_PLAIN_ENGLISH[feature][0 if is_pos else 1]
    if is_pos:
        return "Recent price and market behavior support this outlook"
    return "Recent market signals suggest staying cautious"


# ------------------------------------------------------------------------------
# Data Models for Per-Stock Optimized Parameters & Investor Plans
# ------------------------------------------------------------------------------


@dataclass(frozen=True)
class StockOptimalProfile:
    """Best stock-specific investing parameters discovered from historical OOF data."""

    symbol: str
    sector: str
    sector_label: str
    # Optimized investing parameters
    min_conviction: float
    min_prob_bull: float
    min_prob_edge: float
    target_hold_days: int
    stop_loss_pct: float        # negative decimal, e.g. -0.05 for -5%
    take_profit_pct: float      # positive decimal, e.g. 0.08 for +8%
    recommended_max_allocation_pct: float  # % of total portfolio (0..25)
    # Historical stock characteristics
    median_daily_vol_pct: float
    annualized_vol_pct: float
    risk_level: str             # "LOW" | "MEDIUM" | "HIGH"
    liquidity_pass_rate_pct: float
    is_investable: bool
    # Historical backtest proof using these tuned parameters (net of all NEPSE fees)
    backtest_trades: int
    backtest_win_rate_pct: float
    backtest_avg_net_return_pct: float
    backtest_total_net_return_pct: float
    backtest_profit_factor: float
    backtest_max_drawdown_pct: float
    backtest_first_half_return_pct: float
    backtest_second_half_return_pct: float
    optimization_score: float
    calibration_source: str     # "HISTORICAL_OPTIMIZED" | "DEFENSIVE_FALLBACK"
    analyst_note: str


@dataclass(frozen=True)
class InvestmentCalculation:
    """Exact NPR investment calculator result with real NEPSE statutory fees."""

    symbol: str
    budget_npr: float
    entry_price: float
    target_price: float
    stop_loss_price: float
    shares: int
    actual_invested_npr: float
    unused_cash_npr: float
    buy_brokerage_npr: float
    buy_sebon_npr: float
    buy_dp_npr: float
    total_buy_fees_npr: float
    wacc_per_share: float
    # At target sell
    expected_gross_sell_npr: float
    sell_fees_at_target_npr: float
    cgt_at_target_npr: float
    expected_net_profit_npr: float
    expected_net_return_pct: float
    # At stop-loss sell
    max_loss_npr: float
    max_loss_pct: float
    # Friendly warnings
    small_ticket_warning: bool
    warning_message: str | None


# ------------------------------------------------------------------------------
# Single-Stock Causal NEPSE-Friction Backtest Simulator (Fast Grid Evaluator)
# ------------------------------------------------------------------------------


def _simulate_single_stock_trades(
    dates: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    diff_pcts: np.ndarray,
    limits: np.ndarray,
    prob_bulls: np.ndarray,
    prob_bears: np.ndarray,
    min_prob_bull: float,
    min_prob_edge: float,
    target_hold_days: int,
    stop_loss_pct: float,
    take_profit_pct: float,
    ticket_npr: float = 100_000.0,
    slippage_bps: float = 10.0,
) -> list[tuple[int, float]]:
    """Simulate sequential causal T -> T+1 Open trades for one stock with NEPSE friction.

    Returns a list of ``(entry_idx, net_return_decimal)`` pairs net of brokerage,
    SEBON fee, Rs. 25 DP charge, date-aware CGT, and execution slippage.
    """
    n = len(dates)
    if n < 5:
        return []

    slip = slippage_bps / 10_000.0
    tol = CIRCUIT_LOCK_TOLERANCE * 100.0  # Diff_Pct is in percentage points

    trades: list[tuple[int, float]] = []
    i = 0
    while i < n - 3:
        # Causal entry signal evaluated at Day i close
        if (
            prob_bulls[i] >= min_prob_bull
            and (prob_bulls[i] - prob_bears[i]) >= min_prob_edge
        ):
            entry_idx = i + 1
            if entry_idx >= n - 2:
                break

            # Block entry if upper-circuit locked on entry day
            if diff_pcts[entry_idx] >= (limits[entry_idx] * 100.0 - tol):
                i += 1
                continue

            entry_open = float(opens[entry_idx])
            if entry_open <= 0.0:
                i += 1
                continue

            buy_fill = entry_open * (1.0 + slip)
            qty = int(ticket_npr // (buy_fill * 1.005))
            if qty <= 0:
                i += 1
                continue

            buy_cost = compute_buy_costs(quantity=qty, fill_price=buy_fill)
            wacc = buy_cost.wacc_per_share
            buy_dt = pd.Timestamp(dates[entry_idx]).date()

            stop_price = wacc * (1.0 + stop_loss_pct)
            target_price = wacc * (1.0 + take_profit_pct)

            # Earliest legal sell day under CDSC T+2 settlement
            earliest_sell = entry_idx + SETTLEMENT_DAYS_T_PLUS
            scheduled_exit = min(entry_idx + target_hold_days, n - 1)
            if earliest_sell >= n:
                break

            exit_idx = scheduled_exit
            raw_exit_price = float(closes[scheduled_exit])

            # Scan from T+2 through scheduled_exit for stop-loss or take-profit
            for j in range(earliest_sell, scheduled_exit + 1):
                is_lower_locked = diff_pcts[j] <= -(limits[j] * 100.0 - tol)
                if is_lower_locked:
                    # Cannot sell into lower-circuit lock; defer to next day
                    if j == scheduled_exit:
                        # Defer past scheduled_exit until unlocked
                        k = j + 1
                        while k < n - 1 and diff_pcts[k] <= -(limits[k] * 100.0 - tol):
                            k += 1
                        exit_idx = min(k, n - 1)
                        raw_exit_price = float(closes[exit_idx])
                    continue

                # Conservative order: check stop-loss before take-profit on same bar
                if lows[j] <= stop_price:
                    exit_idx = j
                    raw_exit_price = min(float(opens[j]), stop_price)
                    break
                if highs[j] >= target_price:
                    exit_idx = j
                    raw_exit_price = max(float(opens[j]), target_price)
                    # Cap fill to bar's actual high for realism
                    raw_exit_price = min(raw_exit_price, float(highs[j]))
                    break

            sell_fill = max(0.01, raw_exit_price * (1.0 - slip))
            sell_dt = pd.Timestamp(dates[exit_idx]).date()
            if sell_dt < buy_dt:
                sell_dt = buy_dt + timedelta(days=2)

            sell_cost = compute_sell_costs(
                quantity=qty,
                fill_price=sell_fill,
                wacc_per_share=wacc,
                buy_date=buy_dt,
                sell_date=sell_dt,
                investor_type=InvestorType.INDIVIDUAL,
            )
            net_ret = sell_cost.net_realized_pnl / buy_cost.total_cash_outflow
            trades.append((entry_idx, float(net_ret)))

            # Respect T+2 cash settlement before next re-entry in same stock
            i = exit_idx + SETTLEMENT_DAYS_T_PLUS
        else:
            i += 1

    return trades


def _evaluate_trade_list(
    trades: list[tuple[int, float]],
    mid_idx: int,
) -> dict[str, float]:
    """Compute risk-adjusted performance & walk-forward stability metrics."""
    n = len(trades)
    if n == 0:
        return {
            "n_trades": 0.0,
            "win_rate_pct": 0.0,
            "avg_ret_pct": 0.0,
            "total_ret_pct": 0.0,
            "profit_factor": 0.0,
            "max_dd_pct": 0.0,
            "first_half_ret_pct": 0.0,
            "second_half_ret_pct": 0.0,
            "score": -999.0,
        }

    rets = np.array([r for _, r in trades], dtype=np.float64)
    wins = rets[rets > 0.0]
    losses = rets[rets <= 0.0]

    win_rate = float(len(wins) / n)
    avg_ret = float(np.mean(rets))
    std_ret = float(np.std(rets, ddof=1)) if n > 1 else 0.05

    equity = np.cumprod(1.0 + rets)
    total_ret = float(equity[-1] - 1.0)
    peaks = np.maximum.accumulate(np.concatenate([[1.0], equity]))
    dd = np.concatenate([[1.0], equity]) / peaks - 1.0
    max_dd = float(np.min(dd))

    gross_win = float(np.sum(wins)) if len(wins) else 0.0
    gross_loss = float(np.abs(np.sum(losses))) if len(losses) else 0.0
    if gross_loss > 1e-9:
        profit_factor = min(15.0, gross_win / gross_loss)
    elif gross_win > 0.0:
        profit_factor = 6.0
    else:
        profit_factor = 0.0

    # Walk-forward temporal stability across first half vs second half
    h1 = [r for idx, r in trades if idx < mid_idx]
    h2 = [r for idx, r in trades if idx >= mid_idx]
    h1_ret = float(np.prod(1.0 + np.array(h1)) - 1.0) if h1 else 0.0
    h2_ret = float(np.prod(1.0 + np.array(h2)) - 1.0) if h2 else 0.0

    # Regularized NEPSE analyst objective:
    # Rewards positive net expectancy, healthy profit factor, high win rate,
    # low drawdown, consistency across time halves, and sufficient trade count.
    sample_conf = min(1.0, math.sqrt(n / 8.0))
    sharpe_like = (avg_ret / max(std_ret, 0.015)) * math.sqrt(min(n, 25))
    stability_bonus = 0.0
    if h1 and h2:
        if h1_ret > 0.0 and h2_ret > 0.0:
            stability_bonus = 0.8
        elif h1_ret < -0.05 or h2_ret < -0.05:
            stability_bonus = -0.6

    score = (
        sample_conf * (
            avg_ret * 65.0
            + total_ret * 6.0
            + min(profit_factor, 4.0) * 0.65
            + (win_rate - 0.50) * 2.5
            + min(sharpe_like, 4.0) * 0.5
        )
        + max_dd * 8.0  # negative value penalizes deep drawdowns
        + stability_bonus
    )

    return {
        "n_trades": float(n),
        "win_rate_pct": round(win_rate * 100.0, 1),
        "avg_ret_pct": round(avg_ret * 100.0, 2),
        "total_ret_pct": round(total_ret * 100.0, 2),
        "profit_factor": round(profit_factor, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "first_half_ret_pct": round(h1_ret * 100.0, 2),
        "second_half_ret_pct": round(h2_ret * 100.0, 2),
        "score": round(float(score), 4),
    }


def _classify_risk_and_allocation(
    annualized_vol_pct: float,
    liquidity_pass_rate_pct: float,
    win_rate_pct: float,
    avg_ret_pct: float,
    n_trades: int,
) -> tuple[str, float, bool]:
    """Return ``(risk_level, recommended_max_allocation_pct, is_investable)``."""
    is_investable = liquidity_pass_rate_pct >= 50.0
    if not is_investable:
        return "HIGH", 0.0, False

    if annualized_vol_pct < 22.0:
        risk = "LOW"
        base_alloc = 20.0
    elif annualized_vol_pct < 34.0:
        risk = "MEDIUM"
        base_alloc = 15.0
    else:
        risk = "HIGH"
        base_alloc = 10.0

    # Modulate allocation slightly based on proven historical edge
    if n_trades >= 4 and win_rate_pct >= 65.0 and avg_ret_pct >= 2.0:
        base_alloc = min(25.0, base_alloc + 5.0)
    elif n_trades >= 4 and (avg_ret_pct <= 0.0 or win_rate_pct < 45.0):
        base_alloc = max(5.0, base_alloc - 5.0)
        if risk == "LOW":
            risk = "MEDIUM"

    return risk, round(base_alloc, 1), True


def _build_analyst_note(
    sector_label: str,
    risk_level: str,
    is_investable: bool,
    hold_days: int,
    stop_loss_pct: float,
    take_profit_pct: float,
    n_trades: int,
    win_rate_pct: float,
    avg_ret_pct: float,
) -> str:
    """Create a concise plain-English NEPSE analyst rationale for the tuned settings."""
    if not is_investable:
        return (
            f"Thinly traded {sector_label.lower()} stock with frequent low-volume days. "
            "Not recommended for everyday investors because exiting quickly can be difficult."
        )

    vol_desc = {
        "LOW": "calmer, steadier",
        "MEDIUM": "moderately active",
        "HIGH": "fast-moving, higher-swing",
    }[risk_level]

    sl_str = f"{abs(stop_loss_pct) * 100:.1f}%"
    tp_str = f"{take_profit_pct * 100:.1f}%"

    if n_trades >= 3:
        return (
            f"As a {vol_desc} {sector_label.lower()} stock, past data works best with a "
            f"{hold_days}-day hold, {tp_str} profit goal, and {sl_str} stop-loss "
            f"({win_rate_pct:.0f}% win rate, {avg_ret_pct:+.1f}% avg net return across {n_trades} past setups)."
        )

    return (
        f"Uses defensive {sector_label.lower()} settings ({hold_days}-day hold, "
        f"{tp_str} goal, {sl_str} stop-loss) calibrated to its daily price volatility."
    )


class PerStockParameterOptimizer:
    """Optimizes stock-specific investing parameters across the NEPSE universe."""

    OUTPUT_FILENAME = "stock_optimal_params.json"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.parquet = ParquetStore(self.settings.processed_data_dir)

    def optimize_all(self, save: bool = True) -> dict[str, StockOptimalProfile]:
        """Run per-stock parameter optimization across all stocks in the dataset."""
        oof_df = self.parquet.read(ParquetStore.OOF_PREDICTIONS).copy()
        ohlcv_df = self.parquet.read(ParquetStore.OHLCV_ADJUSTED).copy()
        features_df = self.parquet.read(ParquetStore.FEATURES_MATRIX).copy()

        for frame in (oof_df, ohlcv_df, features_df):
            frame["Date"] = pd.to_datetime(frame["Date"]).dt.normalize()
            frame["Symbol"] = frame["Symbol"].astype(str).str.upper()

        all_symbols = sorted(features_df["Symbol"].unique().tolist())
        profiles: dict[str, StockOptimalProfile] = {}

        for sym in all_symbols:
            sym_feat = features_df.loc[features_df["Symbol"] == sym].sort_values("Date")
            sym_ohlcv = ohlcv_df.loc[ohlcv_df["Symbol"] == sym].sort_values("Date")
            sym_oof = oof_df.loc[oof_df["Symbol"] == sym].sort_values("Date")

            profile = self._optimize_one_stock(sym, sym_feat, sym_ohlcv, sym_oof)
            profiles[sym] = profile

        if save:
            self.save_profiles(profiles)

        return profiles

    def _optimize_one_stock(
        self,
        symbol: str,
        sym_feat: pd.DataFrame,
        sym_ohlcv: pd.DataFrame,
        sym_oof: pd.DataFrame,
    ) -> StockOptimalProfile:
        """Optimize entry, holding, stop-loss, and target parameters for one stock."""
        sector = str(sym_feat["Sector"].iloc[-1]) if not sym_feat.empty else "OTHERS"
        sector_label = friendly_sector_name(sector)

        # Volatility & liquidity profile from full historical feature matrix
        atr_series = pd.to_numeric(sym_feat["Norm_ATR_14"], errors="coerce").dropna()
        med_atr = float(atr_series.median()) if not atr_series.empty else 0.03
        ret_series = pd.to_numeric(sym_feat["Ret_1D"], errors="coerce").dropna()
        ann_vol = float(ret_series.std() * math.sqrt(245.0) * 100.0) if len(ret_series) > 10 else med_atr * math.sqrt(245.0) * 100.0

        # Use recent 60 trading days for current investability/liquidity check
        recent_liq = sym_feat.tail(60)["Passes_Liquidity_Filter"].astype(bool)
        liq_rate_pct = round(float(recent_liq.mean() * 100.0), 1) if len(recent_liq) > 0 else 0.0

        # Volatility-tailored candidate grids (calmer real NEPSE banks vs faster hydro/hotels)
        if med_atr < 0.020:
            stop_candidates = (-0.025, -0.035, -0.05)
            tp_candidates = (0.04, 0.055, 0.08)
        elif med_atr < 0.029:
            stop_candidates = (-0.035, -0.05, -0.065)
            tp_candidates = (0.05, 0.075, 0.105)
        else:
            stop_candidates = (-0.05, -0.07, -0.09)
            tp_candidates = (0.075, 0.105, 0.14)

        edge_candidates = (0.02, 0.05, 0.09, 0.14)
        hold_candidates = (3, 5, 7, 10, 15)

        # Merge OHLCV with OOF predictions aligned strictly on Date
        merged = pd.merge(
            sym_ohlcv[["Date", "Adj_Open", "Adj_High", "Adj_Low", "Adj_Close", "Adj_Diff_Pct"]],
            sym_oof[["Date", "Conviction_Score", "Meta_Prob_Bull", "Meta_Prob_Bear", "Predicted_Label"]],
            on="Date",
            how="left",
        ).sort_values("Date").reset_index(drop=True)

        # Restrict evaluation window to dates where OOF predictions exist (plus trailing bars for exits)
        oof_valid_mask = merged["Meta_Prob_Bull"].notna()
        if int(oof_valid_mask.sum()) >= 30 and liq_rate_pct >= 50.0:
            first_oof_idx = int(np.argmax(oof_valid_mask.to_numpy()))
            eval_df = merged.iloc[first_oof_idx:].reset_index(drop=True)

            dates_arr = eval_df["Date"].to_numpy()
            opens_arr = eval_df["Adj_Open"].to_numpy(dtype=np.float64)
            highs_arr = eval_df["Adj_High"].to_numpy(dtype=np.float64)
            lows_arr = eval_df["Adj_Low"].to_numpy(dtype=np.float64)
            closes_arr = eval_df["Adj_Close"].to_numpy(dtype=np.float64)
            diffs_arr = eval_df["Adj_Diff_Pct"].to_numpy(dtype=np.float64)
            limits_arr = np.array(
                [get_stock_circuit_limit(pd.Timestamp(d).date()) for d in dates_arr],
                dtype=np.float64,
            )

            valid_pb = eval_df["Meta_Prob_Bull"].dropna().to_numpy(dtype=np.float64)
            # Adaptive bullish probability thresholds calibrated to each stock's OOF distribution
            raw_q = np.quantile(valid_pb, [0.60, 0.72, 0.82, 0.90])
            pb_candidates = tuple(
                sorted({round(float(np.clip(q, 0.12, 0.55)), 3) for q in raw_q})
            )

            pbull_arr = eval_df["Meta_Prob_Bull"].fillna(-1.0).to_numpy(dtype=np.float64)
            pbear_arr = eval_df["Meta_Prob_Bear"].fillna(1.0).to_numpy(dtype=np.float64)

            mid_idx = len(eval_df) // 2

            best_tuple: tuple[float, dict[str, Any], dict[str, float]] | None = None
            fallback_tuple: tuple[float, dict[str, Any], dict[str, float]] | None = None

            for min_pb in pb_candidates:
                for min_edge in edge_candidates:
                    for hold_days in hold_candidates:
                        for sl in stop_candidates:
                            for tp in tp_candidates:
                                # Enforce disciplined Reward:Risk >= 1.25x
                                if tp < abs(sl) * 1.25:
                                    continue

                                trades = _simulate_single_stock_trades(
                                    dates=dates_arr,
                                    opens=opens_arr,
                                    highs=highs_arr,
                                    lows=lows_arr,
                                    closes=closes_arr,
                                    diff_pcts=diffs_arr,
                                    limits=limits_arr,
                                    prob_bulls=pbull_arr,
                                    prob_bears=pbear_arr,
                                    min_prob_bull=min_pb,
                                    min_prob_edge=min_edge,
                                    target_hold_days=hold_days,
                                    stop_loss_pct=sl,
                                    take_profit_pct=tp,
                                )
                                stats = _evaluate_trade_list(trades, mid_idx=mid_idx)
                                params = {
                                    "min_conviction": round(min_pb * 100.0, 1),
                                    "min_prob_bull": min_pb,
                                    "min_prob_edge": min_edge,
                                    "target_hold_days": hold_days,
                                    "stop_loss_pct": sl,
                                    "take_profit_pct": tp,
                                }

                                if stats["n_trades"] >= 4:
                                    if best_tuple is None or stats["score"] > best_tuple[0]:
                                        best_tuple = (stats["score"], params, stats)
                                elif stats["n_trades"] >= 2:
                                    if fallback_tuple is None or stats["score"] > fallback_tuple[0]:
                                        fallback_tuple = (stats["score"], params, stats)

            chosen = best_tuple or fallback_tuple
            if chosen is not None:
                _, params, stats = chosen
                n_tr = int(stats["n_trades"])
                risk_level, max_alloc, is_investable = _classify_risk_and_allocation(
                    annualized_vol_pct=ann_vol,
                    liquidity_pass_rate_pct=liq_rate_pct,
                    win_rate_pct=stats["win_rate_pct"],
                    avg_ret_pct=stats["avg_ret_pct"],
                    n_trades=n_tr,
                )
                note = _build_analyst_note(
                    sector_label=sector_label,
                    risk_level=risk_level,
                    is_investable=is_investable,
                    hold_days=int(params["target_hold_days"]),
                    stop_loss_pct=float(params["stop_loss_pct"]),
                    take_profit_pct=float(params["take_profit_pct"]),
                    n_trades=n_tr,
                    win_rate_pct=stats["win_rate_pct"],
                    avg_ret_pct=stats["avg_ret_pct"],
                )
                return StockOptimalProfile(
                    symbol=symbol,
                    sector=sector,
                    sector_label=sector_label,
                    min_conviction=float(params["min_conviction"]),
                    min_prob_bull=float(params["min_prob_bull"]),
                    min_prob_edge=float(params["min_prob_edge"]),
                    target_hold_days=int(params["target_hold_days"]),
                    stop_loss_pct=float(params["stop_loss_pct"]),
                    take_profit_pct=float(params["take_profit_pct"]),
                    recommended_max_allocation_pct=max_alloc,
                    median_daily_vol_pct=round(med_atr * 100.0, 2),
                    annualized_vol_pct=round(ann_vol, 1),
                    risk_level=risk_level,
                    liquidity_pass_rate_pct=liq_rate_pct,
                    is_investable=is_investable,
                    backtest_trades=n_tr,
                    backtest_win_rate_pct=stats["win_rate_pct"],
                    backtest_avg_net_return_pct=stats["avg_ret_pct"],
                    backtest_total_net_return_pct=stats["total_ret_pct"],
                    backtest_profit_factor=stats["profit_factor"],
                    backtest_max_drawdown_pct=stats["max_dd_pct"],
                    backtest_first_half_return_pct=stats["first_half_ret_pct"],
                    backtest_second_half_return_pct=stats["second_half_ret_pct"],
                    optimization_score=stats["score"],
                    calibration_source="HISTORICAL_OPTIMIZED",
                    analyst_note=note,
                )

        # Defensive volatility-calibrated fallback (for illiquid / brand-new stocks)
        default_sl = stop_candidates[1]
        default_tp = tp_candidates[1]
        risk_level, max_alloc, is_investable = _classify_risk_and_allocation(
            annualized_vol_pct=ann_vol,
            liquidity_pass_rate_pct=liq_rate_pct,
            win_rate_pct=0.0,
            avg_ret_pct=0.0,
            n_trades=0,
        )
        note = _build_analyst_note(
            sector_label=sector_label,
            risk_level=risk_level,
            is_investable=is_investable,
            hold_days=5,
            stop_loss_pct=default_sl,
            take_profit_pct=default_tp,
            n_trades=0,
            win_rate_pct=0.0,
            avg_ret_pct=0.0,
        )
        return StockOptimalProfile(
            symbol=symbol,
            sector=sector,
            sector_label=sector_label,
            min_conviction=30.0,
            min_prob_bull=0.30,
            min_prob_edge=0.10,
            target_hold_days=5,
            stop_loss_pct=float(default_sl),
            take_profit_pct=float(default_tp),
            recommended_max_allocation_pct=max_alloc,
            median_daily_vol_pct=round(med_atr * 100.0, 2),
            annualized_vol_pct=round(ann_vol, 1),
            risk_level=risk_level,
            liquidity_pass_rate_pct=liq_rate_pct,
            is_investable=is_investable,
            backtest_trades=0,
            backtest_win_rate_pct=0.0,
            backtest_avg_net_return_pct=0.0,
            backtest_total_net_return_pct=0.0,
            backtest_profit_factor=0.0,
            backtest_max_drawdown_pct=0.0,
            backtest_first_half_return_pct=0.0,
            backtest_second_half_return_pct=0.0,
            optimization_score=0.0,
            calibration_source="DEFENSIVE_FALLBACK",
            analyst_note=note,
        )

    def output_path(self) -> Path:
        """Return path to ``data/processed/stock_optimal_params.json``."""
        return self.parquet.path_for(self.OUTPUT_FILENAME)

    def save_profiles(self, profiles: dict[str, StockOptimalProfile]) -> Path:
        """Persist per-stock optimal profiles cleanly to JSON."""
        path = self.output_path()
        payload = {
            "generated_at": date.today().isoformat(),
            "total_stocks": len(profiles),
            "stocks": {sym: asdict(prof) for sym, prof in sorted(profiles.items())},
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load_profiles(cls, processed_dir: Path) -> dict[str, StockOptimalProfile]:
        """Load persisted per-stock optimal profiles from disk."""
        path = Path(processed_dir) / cls.OUTPUT_FILENAME
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {
            sym: StockOptimalProfile(**vals)
            for sym, vals in raw.get("stocks", {}).items()
        }


# ------------------------------------------------------------------------------
# Everyday Investor Action & Exact NPR Investment Calculator
# ------------------------------------------------------------------------------


def evaluate_investor_action(
    signal_row: pd.Series,
    profile: StockOptimalProfile,
) -> tuple[str, str, str]:
    """Classify a stock into ``(action, confidence_label, one_line_summary)``.

    Actions:
    - ``BUY``: Liquid, not circuit-locked, bullish prediction meets that stock's
      historically optimized conviction & probability-edge thresholds.
    - ``WATCH``: Liquid stock that is neutral or mildly bullish (below entry threshold).
    - ``AVOID``: Illiquid stock, bearish signal, or circuit-locked.
    """
    passes_liq = bool(signal_row.get("Passes_Liquidity_Filter", False))
    is_locked = bool(signal_row.get("Is_Circuit_Locked", False))
    pred_label = str(signal_row.get("Predicted_Label", "NEUTRAL")).upper()
    conv = float(signal_row.get("Conviction_Score", 0.0))
    prob_bull = float(signal_row.get("Meta_Prob_Bull", 0.0))
    prob_bear = float(signal_row.get("Meta_Prob_Bear", 0.0))
    prob_edge = prob_bull - prob_bear

    if not passes_liq or not profile.is_investable:
        return (
            "AVOID",
            "Low Volume",
            "Too thinly traded — hard to sell quickly when you need your cash.",
        )

    if is_locked:
        return (
            "AVOID",
            "Circuit Locked",
            "Price is currently locked at daily circuit limit — avoid chasing.",
        )

    if pred_label == "BEARISH" or prob_bear >= prob_bull + 0.08:
        return (
            "AVOID",
            "Weak Trend",
            "Downside risk outweighs upside right now — better to stay on the sidelines.",
        )

    meets_stock_params = (
        prob_bull >= profile.min_prob_bull
        and prob_edge >= profile.min_prob_edge
        and prob_bull > prob_bear
    )

    has_positive_history = (
        profile.backtest_trades == 0
        or (profile.backtest_avg_net_return_pct > 0.0 and profile.backtest_win_rate_pct >= 50.0)
    )

    if meets_stock_params and has_positive_history:
        if prob_bull >= profile.min_prob_bull + 0.06 and profile.backtest_win_rate_pct >= 65.0:
            strength = "Strong Buy"
        else:
            strength = "Good Setup"
        return (
            "BUY",
            strength,
            (
                f"Matches {profile.symbol}'s proven setup — aim for "
                f"+{profile.take_profit_pct * 100:.1f}% in ~{profile.target_hold_days} days "
                f"with a {abs(profile.stop_loss_pct) * 100:.1f}% stop-loss."
            ),
        )

    if meets_stock_params and not has_positive_history:
        return (
            "WATCH",
            "Mixed History",
            "Short-term momentum is improving, but past setups on this stock were choppy — wait for clearer confirmation.",
        )

    # Liquid, non-bearish stock that hasn't crossed its tuned entry bar yet
    if prob_edge >= 0.02 and prob_bull >= profile.min_prob_bull * 0.75:
        return (
            "WATCH",
            "Almost Ready",
            "Leaning positive, but wait for stronger buying confirmation before entering.",
        )

    return (
        "WATCH",
        "Wait",
        "No strong move yet — hold if you already own it, or wait for a clearer trend.",
    )


def calculate_investment_plan(
    symbol: str,
    budget_npr: float,
    entry_price: float,
    target_price: float,
    stop_loss_price: float,
    hold_trading_days: int = 5,
    as_of_date: date | None = None,
    investor_type: InvestorType = InvestorType.INDIVIDUAL,
) -> InvestmentCalculation:
    """Calculate exact NEPSE shares, fees, net profit at target, and max loss at stop."""
    if budget_npr <= 0.0:
        raise ValueError("budget_npr must be strictly positive")
    if entry_price <= 0.0:
        raise ValueError("entry_price must be strictly positive")

    buy_dt = as_of_date or date.today()
    # Convert trading days to approximate calendar days for CGT check
    sell_dt = buy_dt + timedelta(days=max(2, int(round(hold_trading_days * 1.4))))

    # Find max whole shares affordable including NEPSE buy fees
    est_shares = int(budget_npr // entry_price)
    shares = 0
    buy_cost = None
    while est_shares > 0:
        cand = compute_buy_costs(quantity=est_shares, fill_price=entry_price)
        if cand.total_cash_outflow <= budget_npr + 1e-6:
            shares = est_shares
            buy_cost = cand
            break
        est_shares -= 1

    if shares <= 0 or buy_cost is None:
        return InvestmentCalculation(
            symbol=symbol.upper(),
            budget_npr=round(budget_npr, 2),
            entry_price=round(entry_price, 2),
            target_price=round(target_price, 2),
            stop_loss_price=round(stop_loss_price, 2),
            shares=0,
            actual_invested_npr=0.0,
            unused_cash_npr=round(budget_npr, 2),
            buy_brokerage_npr=0.0,
            buy_sebon_npr=0.0,
            buy_dp_npr=0.0,
            total_buy_fees_npr=0.0,
            wacc_per_share=0.0,
            expected_gross_sell_npr=0.0,
            sell_fees_at_target_npr=0.0,
            cgt_at_target_npr=0.0,
            expected_net_profit_npr=0.0,
            expected_net_return_pct=0.0,
            max_loss_npr=0.0,
            max_loss_pct=0.0,
            small_ticket_warning=True,
            warning_message=(
                f"Budget of Rs. {budget_npr:,.0f} is too small to buy even 1 share at Rs. {entry_price:,.2f} plus NEPSE fees."
            ),
        )

    sell_target = compute_sell_costs(
        quantity=shares,
        fill_price=target_price,
        wacc_per_share=buy_cost.wacc_per_share,
        buy_date=buy_dt,
        sell_date=sell_dt,
        investor_type=investor_type,
    )
    sell_stop = compute_sell_costs(
        quantity=shares,
        fill_price=max(1.0, stop_loss_price),
        wacc_per_share=buy_cost.wacc_per_share,
        buy_date=buy_dt,
        sell_date=sell_dt,
        investor_type=investor_type,
    )

    small_ticket = buy_cost.total_cash_outflow < 25_000.0
    warning_msg: str | None = None
    if small_ticket:
        warning_msg = (
            "Tip: Orders below Rs. 25,000 pay a higher fee percentage because of the "
            "Rs. 25 CDSC DP charge on both buying and selling."
        )

    return InvestmentCalculation(
        symbol=symbol.upper(),
        budget_npr=round(budget_npr, 2),
        entry_price=round(entry_price, 2),
        target_price=round(target_price, 2),
        stop_loss_price=round(stop_loss_price, 2),
        shares=shares,
        actual_invested_npr=round(buy_cost.total_cash_outflow, 2),
        unused_cash_npr=round(max(0.0, budget_npr - buy_cost.total_cash_outflow), 2),
        buy_brokerage_npr=round(buy_cost.brokerage_fee, 2),
        buy_sebon_npr=round(buy_cost.sebon_fee, 2),
        buy_dp_npr=round(buy_cost.dp_fee, 2),
        total_buy_fees_npr=round(buy_cost.total_fees, 2),
        wacc_per_share=round(buy_cost.wacc_per_share, 2),
        expected_gross_sell_npr=round(sell_target.gross_amount, 2),
        sell_fees_at_target_npr=round(sell_target.total_sell_fees, 2),
        cgt_at_target_npr=round(sell_target.cgt_amount, 2),
        expected_net_profit_npr=round(sell_target.net_realized_pnl, 2),
        expected_net_return_pct=round(
            (sell_target.net_realized_pnl / buy_cost.total_cash_outflow) * 100.0, 2
        ),
        max_loss_npr=round(sell_stop.net_realized_pnl, 2),
        max_loss_pct=round(
            (sell_stop.net_realized_pnl / buy_cost.total_cash_outflow) * 100.0, 2
        ),
        small_ticket_warning=small_ticket,
        warning_message=warning_msg,
    )


def run_stock_optimization(settings: Settings | None = None) -> dict[str, StockOptimalProfile]:
    """Convenience CLI / module entrypoint to run and persist per-stock optimization."""
    return PerStockParameterOptimizer(settings=settings).optimize_all(save=True)


if __name__ == "__main__":
    profiles = run_stock_optimization()
    print(f"Optimized parameters for {len(profiles)} NEPSE stocks:")
    header = (
        f"{'Symbol':<7} {'Sector':<18} {'Conv':>5} {'Edge':>5} {'Hold':>4} "
        f"{'SL%':>6} {'TP%':>6} {'Alloc':>5} {'Risk':<6} {'Trades':>6} {'Win%':>6} {'Avg%':>6} {'Tot%':>7}"
    )
    print(header)
    print("-" * len(header))
    for sym, p in sorted(profiles.items()):
        print(
            f"{sym:<7} {p.sector_label:<18} {p.min_conviction:>5.1f} {p.min_prob_edge:>5.2f} "
            f"{p.target_hold_days:>4d} {p.stop_loss_pct*100:>6.1f} {p.take_profit_pct*100:>6.1f} "
            f"{p.recommended_max_allocation_pct:>4.0f}% {p.risk_level:<6} {p.backtest_trades:>6d} "
            f"{p.backtest_win_rate_pct:>5.1f}% {p.backtest_avg_net_return_pct:>+5.1f}% {p.backtest_total_net_return_pct:>+6.1f}%"
        )
