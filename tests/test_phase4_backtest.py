"""Unit & Microstructure Verification Tests for Phase 4 NEPSE Backtesting Engine."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from backtest.costs import (
    InvestorType,
    compute_brokerage_fee,
    compute_buy_costs,
    compute_sell_costs,
    get_brokerage_rate,
    update_wacc,
)
from backtest.engine import BacktestConfig, NepseBacktestEngine
from backtest.metrics import build_backtest_report


def test_tiered_whole_trade_brokerage_slabs_and_min_fee() -> None:
    # Minimum Rs. 10 floor for tiny trades
    rate_small, fee_small = compute_brokerage_fee(1_000.0)
    assert rate_small == pytest.approx(0.0036)
    assert fee_small == pytest.approx(10.0)

    # Exact SEBON slab boundary checks
    assert get_brokerage_rate(50_000.0) == pytest.approx(0.0036)
    assert get_brokerage_rate(50_001.0) == pytest.approx(0.0033)
    assert get_brokerage_rate(500_000.0) == pytest.approx(0.0033)
    assert get_brokerage_rate(500_001.0) == pytest.approx(0.0031)
    assert get_brokerage_rate(2_000_000.0) == pytest.approx(0.0031)
    assert get_brokerage_rate(2_000_001.0) == pytest.approx(0.0027)
    assert get_brokerage_rate(10_000_000.0) == pytest.approx(0.0027)
    assert get_brokerage_rate(10_000_001.0) == pytest.approx(0.0024)

    # Whole-trade fee verification on Rs. 1,00,000 -> 0.33% = Rs. 330
    _, fee_1l = compute_brokerage_fee(100_000.0)
    assert fee_1l == pytest.approx(330.0)


def test_wacc_sebon_dp_and_sept_2026_cgt_transition() -> None:
    # Buy 200 shares @ Rs. 500 = Rs. 1,00,000 gross
    # Brokerage = 330.00, SEBON = 15.00, DP = 25.00 -> Total Outflow = 100,370.00 -> WACC = 501.85
    buy = compute_buy_costs(quantity=200, fill_price=500.0)
    assert buy.brokerage_fee == pytest.approx(330.0)
    assert buy.sebon_fee == pytest.approx(15.0)
    assert buy.dp_fee == pytest.approx(25.0)
    assert buy.total_cash_outflow == pytest.approx(100_370.0)
    assert buy.wacc_per_share == pytest.approx(501.85)

    # WACC update check when averaging up
    buy2 = compute_buy_costs(quantity=200, fill_price=600.0)
    combined_wacc = update_wacc(buy.quantity, buy.wacc_per_share, buy2)
    assert combined_wacc == pytest.approx((buy.total_cash_outflow + buy2.total_cash_outflow) / 400.0)

    # Short-term profitable sell (<=365d) BEFORE 2026-09-22 -> 7.5% CGT
    sell_pre_st = compute_sell_costs(
        quantity=200,
        fill_price=600.0,
        wacc_per_share=buy.wacc_per_share,
        buy_date=date(2026, 8, 1),
        sell_date=date(2026, 9, 21),
        investor_type=InvestorType.INDIVIDUAL,
    )
    assert sell_pre_st.cgt_rate == pytest.approx(0.075)
    assert sell_pre_st.cgt_amount == pytest.approx(sell_pre_st.taxable_gain * 0.075, abs=1e-3)

    # Short-term profitable sell (<=365d) ON/AFTER 2026-09-22 -> 5.0% CGT
    sell_post_st = compute_sell_costs(
        quantity=200,
        fill_price=600.0,
        wacc_per_share=buy.wacc_per_share,
        buy_date=date(2026, 8, 1),
        sell_date=date(2026, 9, 22),
        investor_type=InvestorType.INDIVIDUAL,
    )
    assert sell_post_st.cgt_rate == pytest.approx(0.05)
    assert sell_post_st.cgt_amount < sell_pre_st.cgt_amount

    # Long-term profitable sell (>365d) BEFORE vs AFTER 2026-09-22 -> 5.0% vs 3.75% CGT
    sell_pre_lt = compute_sell_costs(
        quantity=200,
        fill_price=600.0,
        wacc_per_share=buy.wacc_per_share,
        buy_date=date(2025, 1, 1),
        sell_date=date(2026, 9, 21),
        investor_type=InvestorType.INDIVIDUAL,
    )
    sell_post_lt = compute_sell_costs(
        quantity=200,
        fill_price=600.0,
        wacc_per_share=buy.wacc_per_share,
        buy_date=date(2025, 1, 1),
        sell_date=date(2026, 9, 22),
        investor_type=InvestorType.INDIVIDUAL,
    )
    assert sell_pre_lt.cgt_rate == pytest.approx(0.05)
    assert sell_post_lt.cgt_rate == pytest.approx(0.0375)

    # Institutional CGT stays 10.0%
    sell_inst = compute_sell_costs(
        quantity=200,
        fill_price=600.0,
        wacc_per_share=buy.wacc_per_share,
        buy_date=date(2025, 1, 1),
        sell_date=date(2026, 10, 1),
        investor_type=InvestorType.INSTITUTIONAL,
    )
    assert sell_inst.cgt_rate == pytest.approx(0.10)

    # Losing trade pays ZERO CGT
    sell_loss = compute_sell_costs(
        quantity=200,
        fill_price=450.0,
        wacc_per_share=buy.wacc_per_share,
        buy_date=date(2026, 8, 1),
        sell_date=date(2026, 9, 25),
    )
    assert sell_loss.taxable_gain < 0.0
    assert sell_loss.cgt_amount == 0.0
    assert sell_loss.cgt_rate == 0.0


def test_t2_share_and_cash_settlement_lockouts() -> None:
    # 7 trading days:
    # Day 0: Bullish signal on NABIL -> queued for Day 1 Open
    # Day 1: NABIL fills at Open=500 (uses ~90% of cash), then crashes to Close=460 (-8% stop loss!)
    # Day 2 (T_fill+1): Shares NOT yet T+2 settled -> CANNOT sell!
    # Day 3 (T_fill+2): Shares settled -> sells at Open=460; cash enters Pending_Settlement_Cash!
    # Day 3 Close: Strong Bullish signal on SHIVM -> queued for Day 4 Open
    # Day 4 (T_sell+1): Cash still locked in CDSC -> SHIVM buy skipped due to insufficient settled cash!
    # Day 5 (T_sell+2): Cash unlocks into Settled_Cash!
    dates = [
        "2025-05-04",
        "2025-05-05",
        "2025-05-06",
        "2025-05-07",
        "2025-05-08",
        "2025-05-11",
        "2025-05-12",
    ]
    nabil_opens = [500.0, 500.0, 460.0, 460.0, 460.0, 460.0, 460.0]
    nabil_closes = [500.0, 460.0, 460.0, 460.0, 460.0, 460.0, 460.0]

    bars = []
    for i, d in enumerate(dates):
        bars.append(
            {
                "Date": d,
                "Symbol": "NABIL",
                "Sector": "BANKING",
                "Adj_Open": nabil_opens[i],
                "Adj_High": max(nabil_opens[i], nabil_closes[i]) + 2.0,
                "Adj_Low": min(nabil_opens[i], nabil_closes[i]) - 2.0,
                "Adj_Close": nabil_closes[i],
                "Volume": 50_000.0,
                "Adj_Diff_Pct": -8.0 if i == 1 else 0.0,
                "Is_Upper_Circuit": False,
                "Is_Lower_Circuit": False,
                "Is_Circuit_Locked": False,
            }
        )
        bars.append(
            {
                "Date": d,
                "Symbol": "SHIVM",
                "Sector": "MANUFACTURING",
                "Adj_Open": 500.0,
                "Adj_High": 505.0,
                "Adj_Low": 495.0,
                "Adj_Close": 500.0,
                "Volume": 50_000.0,
                "Adj_Diff_Pct": 0.0,
                "Is_Upper_Circuit": False,
                "Is_Lower_Circuit": False,
                "Is_Circuit_Locked": False,
            }
        )
    ohlcv_df = pd.DataFrame(bars)

    oof_df = pd.DataFrame(
        [
            # Day 0 close: buy NABIL
            {
                "Date": dates[0],
                "Symbol": "NABIL",
                "Sector": "BANKING",
                "Meta_Prob_Bear": 0.08,
                "Meta_Prob_Neut": 0.12,
                "Meta_Prob_Bull": 0.80,
                "Predicted_Label": "BULLISH",
                "Conviction_Score": 82.0,
                "Norm_ATR_14": 0.025,
                "Meta_Is_OOS": True,
            },
            # Day 3 close: buy SHIVM (cash from NABIL sell on Day 3 is still T+2 locked on Day 4!)
            {
                "Date": dates[3],
                "Symbol": "SHIVM",
                "Sector": "MANUFACTURING",
                "Meta_Prob_Bear": 0.08,
                "Meta_Prob_Neut": 0.12,
                "Meta_Prob_Bull": 0.80,
                "Predicted_Label": "BULLISH",
                "Conviction_Score": 85.0,
                "Norm_ATR_14": 0.025,
                "Meta_Is_OOS": True,
            },
        ]
    )

    cfg = BacktestConfig(
        initial_capital_npr=100_000.0,
        max_concurrent_positions=1,
        max_single_position_weight=0.95,
        min_ticket_npr=25_000.0,
        stop_loss_pct=-0.05,
        slippage_bps=0.0,
        settlement_days=2,
    )
    res = NepseBacktestEngine(cfg).run(oof_df, ohlcv_df)

    # 1. NABIL bought on Day 1 (2025-05-05), stop-loss triggered on Day 1 close,
    #    blocked on Day 2 (T+1), and sold strictly on Day 3 (2025-05-07 = T+2)!
    assert len(res.trades) == 1
    tr = res.trades.iloc[0]
    assert tr["Symbol"] == "NABIL"
    assert tr["Entry_Date"] == dates[1]
    assert tr["Exit_Date"] == dates[3]
    assert tr["Holding_Trading_Days"] == 2
    assert tr["Exit_Reason"] == "STOP_LOSS_5PCT"
    assert res.diagnostics.t2_share_lock_deferrals >= 1

    # 2. Cash proceeds locked on Day 3 & Day 4 -> SHIVM skipped on Day 4 -> cash unlocks on Day 5!
    eq = res.equity_curve
    assert eq.loc[3, "Pending_Settlement_Cash"] > 70_000.0
    assert eq.loc[4, "Pending_Settlement_Cash"] > 70_000.0
    assert eq.loc[5, "Pending_Settlement_Cash"] == pytest.approx(0.0)
    assert eq.loc[5, "Settled_Cash"] > 80_000.0
    assert res.diagnostics.insufficient_settled_cash_skips >= 1


def test_circuit_lock_buy_rejection_and_sell_deferral_across_2026_regimes() -> None:
    # Case A (Post-April 20, 2026 ±15% regime):
    # - Day 0 Close: signals on UPPER and NABIL
    # - Day 1 Open (2026-04-27): UPPER is +15% zero-volume upper-circuit-locked -> BUY BLOCKED!
    #   NABIL is +12% liquid (legal under ±15%, NOT locked) -> BUY FILLS!
    # - Day 6 Open (5D target exit): NABIL hits -15% zero-volume lower-circuit lock -> SELL DEFERRED!
    # - Day 7 Open: NABIL liquidity resumes -> SELL FILLS!
    dates = [
        "2026-04-24",
        "2026-04-27",
        "2026-04-28",
        "2026-04-29",
        "2026-04-30",
        "2026-05-01",
        "2026-05-04",
        "2026-05-05",
    ]
    bars = []
    for i, d in enumerate(dates):
        # UPPER is upper-circuit-locked at +15% with zero volume on Day 1
        bars.append(
            {
                "Date": d,
                "Symbol": "UPPER",
                "Sector": "HYDROPOWER",
                "Adj_Open": 230.0 if i == 1 else 200.0,
                "Adj_High": 230.0 if i == 1 else 205.0,
                "Adj_Low": 230.0 if i == 1 else 198.0,
                "Adj_Close": 230.0 if i == 1 else 200.0,
                "Volume": 0.0 if i == 1 else 50_000.0,
                "Adj_Diff_Pct": 15.0 if i == 1 else 0.0,
                "Is_Upper_Circuit": (i == 1),
                "Is_Lower_Circuit": False,
                "Is_Circuit_Locked": (i == 1),
            }
        )
        # NABIL rallies +12% with high volume on Day 1 (fills!), then lower-circuit-locks -15% on Day 6
        bars.append(
            {
                "Date": d,
                "Symbol": "NABIL",
                "Sector": "BANKING",
                "Adj_Open": 560.0 if i == 1 else (480.0 if i == 6 else 570.0),
                "Adj_High": 565.0 if i == 1 else (480.0 if i == 6 else 575.0),
                "Adj_Low": 555.0 if i == 1 else (480.0 if i == 6 else 565.0),
                "Adj_Close": 560.0 if i == 1 else (480.0 if i == 6 else 570.0),
                "Volume": 0.0 if i == 6 else 80_000.0,
                "Adj_Diff_Pct": 12.0 if i == 1 else (-15.0 if i == 6 else 0.0),
                "Is_Upper_Circuit": False,
                "Is_Lower_Circuit": (i == 6),
                "Is_Circuit_Locked": (i == 6),
            }
        )
    ohlcv_df = pd.DataFrame(bars)

    oof_df = pd.DataFrame(
        [
            {
                "Date": dates[0],
                "Symbol": "UPPER",
                "Sector": "HYDROPOWER",
                "Meta_Prob_Bear": 0.05,
                "Meta_Prob_Neut": 0.10,
                "Meta_Prob_Bull": 0.85,
                "Predicted_Label": "BULLISH",
                "Conviction_Score": 88.0,
                "Norm_ATR_14": 0.025,
                "Meta_Is_OOS": True,
            },
            {
                "Date": dates[0],
                "Symbol": "NABIL",
                "Sector": "BANKING",
                "Meta_Prob_Bear": 0.08,
                "Meta_Prob_Neut": 0.12,
                "Meta_Prob_Bull": 0.80,
                "Predicted_Label": "BULLISH",
                "Conviction_Score": 80.0,
                "Norm_ATR_14": 0.025,
                "Meta_Is_OOS": True,
            },
        ]
    )

    cfg = BacktestConfig(
        initial_capital_npr=500_000.0,
        target_hold_trading_days=5,
        slippage_bps=0.0,
        liquidate_at_end=False,
    )
    res = NepseBacktestEngine(cfg).run(oof_df, ohlcv_df)

    # UPPER buy blocked at +15% circuit lock
    assert res.diagnostics.upper_circuit_blocked_buys == 1
    # NABIL filled on Day 1 (+12% allowed under ±15% post-April 2026 rules!),
    # exit deferred on Day 6 (-15% lower circuit lock), filled on Day 7!
    assert res.diagnostics.lower_circuit_deferred_sells == 1
    assert len(res.trades) == 1
    tr = res.trades.iloc[0]
    assert tr["Symbol"] == "NABIL"
    assert tr["Entry_Date"] == dates[1]
    assert tr["Exit_Date"] == dates[7]
    assert tr["Holding_Trading_Days"] == 6

    report = build_backtest_report(res.equity_curve, res.trades, cfg.initial_capital_npr)
    assert report.trades.total_trades == 1
    assert report.trades.total_friction_npr > 0.0
