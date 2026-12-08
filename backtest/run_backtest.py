"""CLI & Programmatic Runner for Phase 4 NEPSE-Realistic Backtesting."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from backtest.engine import BacktestConfig, BacktestResult, NepseBacktestEngine
from backtest.metrics import BacktestReport, build_backtest_report
from data_pipeline.database import ParquetStore


def run_phase4_backtest(
    config: BacktestConfig | None = None,
    parquet_store: ParquetStore | None = None,
    save_outputs: bool = True,
) -> tuple[BacktestResult, BacktestReport]:
    """Load OOF predictions and adjusted OHLCV, run NEPSE backtest, and persist outputs."""
    store = parquet_store or ParquetStore()
    oof_df = store.read(ParquetStore.OOF_PREDICTIONS)
    ohlcv_adj = store.read(ParquetStore.OHLCV_ADJUSTED)
    sector_idx = (
        store.read(ParquetStore.SECTOR_INDICES)
        if store.exists(ParquetStore.SECTOR_INDICES)
        else None
    )

    cfg = config or BacktestConfig()
    engine = NepseBacktestEngine(config=cfg)
    result = engine.run(
        oof_predictions_df=oof_df,
        ohlcv_adjusted_df=ohlcv_adj,
        nepse_index_df=sector_idx,
    )
    report = build_backtest_report(
        equity_df=result.equity_curve,
        trades_df=result.trades,
        initial_capital_npr=cfg.initial_capital_npr,
    )

    if save_outputs:
        store.write(
            result.equity_curve,
            ParquetStore.BACKTEST_EQUITY,
            sort_by=["Date"],
            dedup_subset=["Date"],
        )
        if not result.trades.empty:
            store.write(
                result.trades,
                ParquetStore.BACKTEST_TRADES,
                sort_by=["Entry_Date", "Symbol"],
            )
        else:
            store.write(result.trades, ParquetStore.BACKTEST_TRADES)

        summary_path = store.base_dir / "backtest_summary.json"
        summary_payload = {
            "report": asdict(report),
            "diagnostics": asdict(result.diagnostics),
            "config": asdict(cfg),
        }
        summary_path.write_text(
            json.dumps(summary_payload, indent=2, default=str),
            encoding="utf-8",
        )

    return result, report


if __name__ == "__main__":
    res, rep = run_phase4_backtest()
    print(f"Backtest Window: {rep.start_date} -> {rep.end_date} ({rep.trading_days} trading days)")
    print(
        f"Initial Capital: Rs. {rep.initial_capital_npr:,.2f} -> "
        f"Final Equity (Net): Rs. {rep.final_equity_npr:,.2f}"
    )
    for m in (rep.strategy, rep.nepse_benchmark, rep.ew_benchmark):
        print(
            f"  [{m.name:<28}] TotalRet={m.total_return_pct:+6.2f}% | "
            f"CAGR={m.cagr_pct:+6.2f}% | Sharpe={m.sharpe_ratio:5.3f} | "
            f"Sortino={m.sortino_ratio:5.3f} | MaxDD={m.max_drawdown_pct:6.2f}%"
        )
    t = rep.trades
    print(
        f"Trades: {t.total_trades} | WinRate={t.win_rate_pct:.2f}% | "
        f"ProfitFactor={t.profit_factor:.3f} | AvgWin={t.avg_win_pct:+.2f}% | "
        f"AvgLoss={t.avg_loss_pct:+.2f}% | AvgHold={t.avg_holding_trading_days:.2f}d"
    )
    print(
        f"Friction Drag: Total=Rs. {t.total_friction_npr:,.2f} "
        f"({t.friction_drag_pct_of_initial:.2f}% of initial) | "
        f"Brokerage=Rs. {t.total_brokerage_npr:,.2f} | SEBON=Rs. {t.total_sebon_npr:,.2f} | "
        f"DP=Rs. {t.total_dp_npr:,.2f} | CGT=Rs. {t.total_cgt_npr:,.2f} | "
        f"Slippage=Rs. {t.total_slippage_npr:,.2f}"
    )
    print(f"Diagnostics: {res.diagnostics}")
