"""Interactive NEPSE Backtest & Friction Drag Simulator Route."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException
import pandas as pd

from api.dependencies import NepseDataService, get_data_service
from api.models import (
    BacktestSimulateRequest,
    BacktestSimulateResponse,
    EquityPointModel,
    FrictionBreakdownModel,
    RiskMetricsModel,
    TradeLedgerItemModel,
)
from backtest.costs import InvestorType
from backtest.engine import BacktestConfig, NepseBacktestEngine
from backtest.metrics import build_backtest_report
from data_pipeline.database import ParquetStore

router = APIRouter(prefix="/api/backtest", tags=["Backtest Simulator"])


@router.post("/simulate", response_model=BacktestSimulateResponse)
def simulate_backtest(
    payload: BacktestSimulateRequest,
    service: NepseDataService = Depends(get_data_service),
) -> BacktestSimulateResponse:
    """Dynamically run the Phase 4 NEPSE-friction backtest engine with custom parameters."""
    try:
        oof_df = service.read_parquet(ParquetStore.OOF_PREDICTIONS)
        ohlcv_adj = service.read_parquet(ParquetStore.OHLCV_ADJUSTED)
        sector_idx = service.read_parquet(ParquetStore.SECTOR_INDICES)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    cfg = BacktestConfig(
        initial_capital_npr=payload.initial_capital,
        min_conviction=payload.min_conviction,
        max_concurrent_positions=payload.max_positions,
        min_prob_edge=payload.min_prob_edge,
        stop_loss_pct=payload.stop_loss_pct,
        slippage_bps=payload.slippage_bps,
        investor_type=InvestorType(payload.investor_type),
    )

    result = NepseBacktestEngine(config=cfg).run(
        oof_predictions_df=oof_df,
        ohlcv_adjusted_df=ohlcv_adj,
        nepse_index_df=sector_idx,
    )
    report = build_backtest_report(
        equity_df=result.equity_curve,
        trades_df=result.trades,
        initial_capital_npr=cfg.initial_capital_npr,
    )

    eq_points = [
        EquityPointModel(
            date=pd.Timestamp(r.Date).date().isoformat(),
            strategy_equity=round(float(r.Total_Equity), 2),
            nepse_benchmark_equity=round(float(r.NEPSE_Benchmark_Equity), 2),
            ew_benchmark_equity=round(float(r.EW_Benchmark_Equity), 2),
            drawdown_pct=round(float(r.Drawdown) * 100.0, 2),
            open_positions=int(r.Open_Positions),
            settled_cash=round(float(r.Settled_Cash), 2),
            pending_settlement_cash=round(float(r.Pending_Settlement_Cash), 2),
        )
        for r in result.equity_curve.itertuples(index=False)
    ]

    recent_trades: list[TradeLedgerItemModel] = []
    if not result.trades.empty:
        tail_trades = result.trades.sort_values("Exit_Date", ascending=False).head(40)
        recent_trades = [
            TradeLedgerItemModel(
                symbol=str(r.Symbol),
                sector=str(r.Sector),
                entry_date=str(r.Entry_Date),
                exit_date=str(r.Exit_Date),
                holding_trading_days=int(r.Holding_Trading_Days),
                quantity=int(r.Quantity),
                entry_price=round(float(r.Entry_Price), 2),
                exit_price=round(float(r.Exit_Price), 2),
                wacc=round(float(r.WACC), 2),
                total_friction_npr=round(float(r.Total_Friction_NPR), 2),
                cgt_paid_npr=round(float(r.CGT_Paid_NPR), 2),
                net_pnl_npr=round(float(r.Net_PnL_NPR), 2),
                net_return_pct=round(float(r.Net_Return_Pct), 2),
                exit_reason=str(r.Exit_Reason),
            )
            for r in tail_trades.itertuples(index=False)
        ]

    t = report.trades
    return BacktestSimulateResponse(
        start_date=report.start_date,
        end_date=report.end_date,
        trading_days=report.trading_days,
        initial_capital_npr=report.initial_capital_npr,
        final_equity_npr=report.final_equity_npr,
        alpha_cagr_vs_nepse_pct=report.alpha_cagr_vs_nepse_pct,
        alpha_cagr_vs_ew_pct=report.alpha_cagr_vs_ew_pct,
        strategy=RiskMetricsModel(**asdict(report.strategy)),
        nepse_benchmark=RiskMetricsModel(**asdict(report.nepse_benchmark)),
        ew_benchmark=RiskMetricsModel(**asdict(report.ew_benchmark)),
        total_trades=t.total_trades,
        win_rate_pct=t.win_rate_pct,
        profit_factor=t.profit_factor,
        avg_win_pct=t.avg_win_pct,
        avg_loss_pct=t.avg_loss_pct,
        avg_holding_trading_days=t.avg_holding_trading_days,
        friction=FrictionBreakdownModel(
            total_brokerage_npr=t.total_brokerage_npr,
            total_sebon_npr=t.total_sebon_npr,
            total_dp_npr=t.total_dp_npr,
            total_cgt_npr=t.total_cgt_npr,
            total_slippage_npr=t.total_slippage_npr,
            total_friction_npr=t.total_friction_npr,
            friction_drag_pct_of_initial=t.friction_drag_pct_of_initial,
        ),
        diagnostics=asdict(result.diagnostics),
        equity_curve=eq_points,
        recent_trades=recent_trades,
    )
