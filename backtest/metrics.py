"""Portfolio Performance, Risk & Friction Drag Analytics for NEPSE Backtests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NEPSE_TRADING_DAYS_PER_YEAR: float = 250.0


@dataclass(frozen=True)
class SeriesRiskMetrics:
    """Standardized risk-adjusted return metrics for a daily equity curve."""

    name: str
    total_return_pct: float
    cagr_pct: float
    annualized_vol_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    calmar_ratio: float


@dataclass(frozen=True)
class TradeAnalytics:
    """Trade-level profitability and NEPSE friction drag summary."""

    total_trades: int
    win_rate_pct: float
    profit_factor: float
    avg_win_pct: float
    avg_loss_pct: float
    avg_holding_trading_days: float
    total_net_pnl_npr: float
    total_brokerage_npr: float
    total_sebon_npr: float
    total_dp_npr: float
    total_cgt_npr: float
    total_slippage_npr: float
    total_friction_npr: float
    friction_drag_pct_of_initial: float


@dataclass(frozen=True)
class BacktestReport:
    """Side-by-side comparison of Strategy vs. NEPSE & Equal-Weight Benchmarks."""

    start_date: str
    end_date: str
    trading_days: int
    initial_capital_npr: float
    final_equity_npr: float
    strategy: SeriesRiskMetrics
    nepse_benchmark: SeriesRiskMetrics
    ew_benchmark: SeriesRiskMetrics
    trades: TradeAnalytics
    alpha_cagr_vs_nepse_pct: float
    alpha_cagr_vs_ew_pct: float


def compute_series_risk_metrics(
    name: str,
    equity: pd.Series,
    trading_days_per_year: float = NEPSE_TRADING_DAYS_PER_YEAR,
) -> SeriesRiskMetrics:
    """Compute CAGR, Sharpe, Sortino, Max Drawdown, and Calmar Ratio."""
    vals = equity.astype(np.float64).to_numpy()
    n = len(vals)
    if n < 2 or vals[0] <= 0.0:
        return SeriesRiskMetrics(name, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    total_ret = (vals[-1] / vals[0]) - 1.0
    years = max((n - 1) / trading_days_per_year, 1.0 / trading_days_per_year)
    cagr = np.power(max(vals[-1] / vals[0], 1e-9), 1.0 / years) - 1.0

    daily_rets = np.diff(vals) / np.maximum(vals[:-1], 1e-9)
    mean_d = float(np.mean(daily_rets))
    std_d = float(np.std(daily_rets, ddof=1)) if len(daily_rets) > 1 else 0.0
    ann_vol = std_d * np.sqrt(trading_days_per_year)

    sharpe = (mean_d / std_d) * np.sqrt(trading_days_per_year) if std_d > 1e-12 else 0.0

    downside = daily_rets[daily_rets < 0.0]
    down_std = float(np.sqrt(np.mean(downside**2))) if len(downside) > 0 else 0.0
    sortino = (mean_d / down_std) * np.sqrt(trading_days_per_year) if down_std > 1e-12 else 0.0

    running_max = np.maximum.accumulate(vals)
    dd_series = (vals / np.maximum(running_max, 1e-9)) - 1.0
    max_dd = float(np.min(dd_series))  # negative fraction

    calmar = (cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    return SeriesRiskMetrics(
        name=name,
        total_return_pct=round(total_ret * 100.0, 2),
        cagr_pct=round(float(cagr) * 100.0, 2),
        annualized_vol_pct=round(ann_vol * 100.0, 2),
        sharpe_ratio=round(sharpe, 3),
        sortino_ratio=round(sortino, 3),
        max_drawdown_pct=round(max_dd * 100.0, 2),
        calmar_ratio=round(calmar, 3),
    )


def compute_trade_analytics(
    trades_df: pd.DataFrame,
    initial_capital_npr: float,
) -> TradeAnalytics:
    """Compute Win Rate, Profit Factor, and exact NEPSE friction breakdown."""
    if trades_df.empty:
        return TradeAnalytics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    pnl = trades_df["Net_PnL_NPR"].astype(np.float64)
    rets = trades_df["Net_Return_Pct"].astype(np.float64)

    wins = pnl[pnl > 0.0]
    losses = pnl[pnl < 0.0]

    win_rate = (len(wins) / len(pnl)) * 100.0
    gross_wins = float(wins.sum())
    gross_losses = abs(float(losses.sum()))
    profit_factor = (
        gross_wins / gross_losses
        if gross_losses > 1e-9
        else (float("inf") if gross_wins > 0.0 else 0.0)
    )

    avg_win_pct = float(rets[pnl > 0.0].mean()) if len(wins) > 0 else 0.0
    avg_loss_pct = float(rets[pnl < 0.0].mean()) if len(losses) > 0 else 0.0
    avg_hold = float(trades_df["Holding_Trading_Days"].mean())

    tot_brok = float(trades_df["Total_Brokerage_NPR"].sum())
    tot_sebon = float(trades_df["Total_SEBON_NPR"].sum())
    tot_dp = float(trades_df["Total_DP_NPR"].sum())
    tot_cgt = float(trades_df["CGT_Paid_NPR"].sum())
    tot_slip = float(trades_df["Slippage_NPR"].sum()) if "Slippage_NPR" in trades_df.columns else 0.0
    tot_fric = tot_brok + tot_sebon + tot_dp + tot_cgt
    fric_pct = (tot_fric / max(initial_capital_npr, 1.0)) * 100.0

    return TradeAnalytics(
        total_trades=len(trades_df),
        win_rate_pct=round(win_rate, 2),
        profit_factor=round(profit_factor, 3) if np.isfinite(profit_factor) else 999.0,
        avg_win_pct=round(avg_win_pct, 2),
        avg_loss_pct=round(avg_loss_pct, 2),
        avg_holding_trading_days=round(avg_hold, 2),
        total_net_pnl_npr=round(float(pnl.sum()), 2),
        total_brokerage_npr=round(tot_brok, 2),
        total_sebon_npr=round(tot_sebon, 2),
        total_dp_npr=round(tot_dp, 2),
        total_cgt_npr=round(tot_cgt, 2),
        total_slippage_npr=round(tot_slip, 2),
        total_friction_npr=round(tot_fric, 2),
        friction_drag_pct_of_initial=round(fric_pct, 2),
    )


def build_backtest_report(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    initial_capital_npr: float,
) -> BacktestReport:
    """Produce a full Strategy vs. Benchmark comparison report."""
    strat = compute_series_risk_metrics("NEPSE_Quant_Strategy_Net", equity_df["Total_Equity"])
    nepse_b = compute_series_risk_metrics("NEPSE_Index_BuyHold", equity_df["NEPSE_Benchmark_Equity"])
    ew_b = compute_series_risk_metrics("EqualWeight_Universe_BuyHold", equity_df["EW_Benchmark_Equity"])
    trade_stats = compute_trade_analytics(trades_df, initial_capital_npr)

    return BacktestReport(
        start_date=pd.Timestamp(equity_df["Date"].iloc[0]).date().isoformat(),
        end_date=pd.Timestamp(equity_df["Date"].iloc[-1]).date().isoformat(),
        trading_days=len(equity_df),
        initial_capital_npr=round(initial_capital_npr, 2),
        final_equity_npr=round(float(equity_df["Total_Equity"].iloc[-1]), 2),
        strategy=strat,
        nepse_benchmark=nepse_b,
        ew_benchmark=ew_b,
        trades=trade_stats,
        alpha_cagr_vs_nepse_pct=round(strat.cagr_pct - nepse_b.cagr_pct, 2),
        alpha_cagr_vs_ew_pct=round(strat.cagr_pct - ew_b.cagr_pct, 2),
    )
