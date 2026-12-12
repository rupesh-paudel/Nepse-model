"""Integration & domain validation tests for Phase 1 NEPSE Ingestion Pipeline."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from config.settings import Settings
from data_pipeline.database import DatabaseManager, ParquetStore
from data_pipeline.ingestors.floorsheet_ingestor import FloorsheetIngestor
from data_pipeline.ingestors.ohlcv_ingestor import OHLCVIngestor
from data_pipeline.liquidity import NepseLiquidityEngine
from data_pipeline.mock_generator import LEAD_WHALES, NepseSyntheticDataGenerator
from data_pipeline.pipeline import Phase1Pipeline
from data_pipeline.schemas import (
    CorporateActionRecord,
    FundamentalRecord,
    LiquiditySnapshot,
    NRBMacroRecord,
    ScripMetadata,
)


def test_ohlcv_ingestor_enforces_nepse_rules() -> None:
    raw = pd.DataFrame(
        [
            # Valid Sunday bar
            {
                "Date": "2025-03-02",
                "Symbol": "nabil",
                "Sector": "banking",
                "Open": 500.0,
                "High": 520.0,
                "Low": 495.0,
                "Close": 515.0,
                "Volume": 50_000,
                "Turnover": 25_750_000.0,
                "Diff_Pct": 3.0,
            },
            # Invalid: Friday (NEPSE closed)
            {
                "Date": "2025-03-07",
                "Symbol": "NABIL",
                "Sector": "BANKING",
                "Open": 515.0,
                "High": 520.0,
                "Low": 510.0,
                "Close": 518.0,
                "Volume": 10_000,
                "Turnover": 5_180_000.0,
                "Diff_Pct": 0.58,
            },
            # Invalid: Diff_Pct breaches +10% circuit limit
            {
                "Date": "2025-03-03",
                "Symbol": "NABIL",
                "Sector": "BANKING",
                "Open": 515.0,
                "High": 580.0,
                "Low": 515.0,
                "Close": 580.0,
                "Volume": 20_000,
                "Turnover": 11_600_000.0,
                "Diff_Pct": 12.6,
            },
            # Invalid: Broken OHLC envelope (High < Close)
            {
                "Date": "2025-03-04",
                "Symbol": "NABIL",
                "Sector": "BANKING",
                "Open": 515.0,
                "High": 510.0,
                "Low": 500.0,
                "Close": 520.0,
                "Volume": 20_000,
                "Turnover": 10_400_000.0,
                "Diff_Pct": 0.97,
            },
        ]
    )

    ingestor = OHLCVIngestor(strict_trading_days=True)
    res = ingestor.validate_and_clean(raw)

    assert res.rows_ingested == 1
    assert res.rows_rejected == 3
    assert res.data.loc[0, "Symbol"] == "NABIL"
    assert res.data.loc[0, "Sector"] == "BANKING"


def test_floorsheet_ingestor_validates_brokers_and_aggregates_flows() -> None:
    raw = pd.DataFrame(
        [
            # Valid trade: Broker 58 buys from Broker 12
            {
                "Contract_No": "202503020000001",
                "Date": "2025-03-02",
                "Symbol": "NABIL",
                "Buyer_Broker": 58,
                "Seller_Broker": 12,
                "Quantity": 1000,
                "Rate": 500.0,
                "Amount": 500_000.0,
            },
            # Valid trade: Broker 42 buys from Broker 58
            {
                "Contract_No": "202503020000002",
                "Date": "2025-03-02",
                "Symbol": "NABIL",
                "Buyer_Broker": 42,
                "Seller_Broker": 58,
                "Quantity": 400,
                "Rate": 505.0,
                "Amount": 202_000.0,
            },
            # Invalid broker ID > 90
            {
                "Contract_No": "202503020000003",
                "Date": "2025-03-02",
                "Symbol": "NABIL",
                "Buyer_Broker": 999,
                "Seller_Broker": 12,
                "Quantity": 100,
                "Rate": 500.0,
                "Amount": 50_000.0,
            },
            # Invalid inconsistent amount
            {
                "Contract_No": "202503020000004",
                "Date": "2025-03-02",
                "Symbol": "NABIL",
                "Buyer_Broker": 34,
                "Seller_Broker": 12,
                "Quantity": 100,
                "Rate": 500.0,
                "Amount": 999_999.0,
            },
        ]
    )

    ingestor = FloorsheetIngestor(strict_trading_days=True)
    res = ingestor.validate_and_clean(raw)
    assert res.rows_ingested == 2
    assert res.rows_rejected == 2

    daily_broker = ingestor.aggregate_daily_broker_flows(res.data)
    b58 = daily_broker.loc[daily_broker["Broker_ID"] == 58].iloc[0]
    assert b58["Buy_Qty"] == 1000
    assert b58["Sell_Qty"] == 400
    assert b58["Net_Qty"] == 600
    assert b58["Net_Amount"] == pytest.approx(298_000.0)


def test_liquidity_engine_flags_circuit_lock_and_thin_turnover() -> None:
    dates = pd.date_range("2025-01-05", periods=5, freq="D")
    df = pd.DataFrame(
        [
            # Liquid scrip: high turnover, normal bar
            {
                "Date": dates[0],
                "Symbol": "NABIL",
                "Sector": "BANKING",
                "Open": 500.0,
                "High": 510.0,
                "Low": 498.0,
                "Close": 508.0,
                "Volume": 40_000.0,
                "Turnover": 20_320_000.0,
                "Diff_Pct": 1.6,
            },
            # Circuit-locked illiquid scrip: +10% with zero volume
            {
                "Date": dates[0],
                "Symbol": "NHPC",
                "Sector": "HYDROPOWER",
                "Open": 220.0,
                "High": 220.0,
                "Low": 220.0,
                "Close": 220.0,
                "Volume": 0.0,
                "Turnover": 0.0,
                "Diff_Pct": 10.0,
            },
        ]
    )

    engine = NepseLiquidityEngine(min_avg_20d_turnover_npr=5_000_000.0)
    out = engine.evaluate_equity_liquidity(df)

    nabil_row = out.loc[out["Symbol"] == "NABIL"].iloc[0]
    nhpc_row = out.loc[out["Symbol"] == "NHPC"].iloc[0]

    assert bool(nabil_row["Is_Circuit_Locked"]) is False
    assert bool(nabil_row["Passes_Liquidity_Filter"]) is True

    assert bool(nhpc_row["Is_Upper_Circuit"]) is True
    assert bool(nhpc_row["Is_Circuit_Locked"]) is True
    assert bool(nhpc_row["Passes_Liquidity_Filter"]) is False


def test_end_to_end_phase1_pipeline_with_synthetic_data(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    db_path = tmp_path / "nepse_test.db"

    # Generate 1.5 years in test for fast execution while exercising corporate actions
    gen = NepseSyntheticDataGenerator(
        raw_data_dir=raw_dir,
        start_date=date(2024, 6, 2),
        end_date=date(2026, 1, 29),
        seed=42,
    )
    gen.generate_all()

    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        raw_data_dir=raw_dir,
        processed_data_dir=proc_dir,
        nepse_data_mode="mock",
    )
    pipeline = Phase1Pipeline(settings=settings)
    summary = pipeline.run()

    assert summary.equity_ohlcv_rows > 5_000
    assert summary.sector_index_rows > 2_000
    assert summary.floorsheet_contracts > 50_000
    assert summary.adjustments_applied >= 5
    assert summary.liquid_scrips_count < summary.total_scrips_count  # Thin scrips filtered

    # Verify Parquet outputs exist and corporate-action book-closure drops are smoothed out
    store = ParquetStore(proc_dir)
    adj_df = store.read(ParquetStore.OHLCV_ADJUSTED)
    ca_df = pd.read_csv(raw_dir / "corporate_actions.csv")

    for row in ca_df.itertuples(index=False):
        sym_df = adj_df.loc[adj_df["Symbol"] == row.Symbol].sort_values("Date").reset_index(drop=True)
        bc_ts = pd.Timestamp(row.Book_Closure_Date)
        ex_rows = sym_df.loc[sym_df["Date"] >= bc_ts]
        if ex_rows.empty:
            continue
        ex_idx = int(ex_rows.index[0])
        if ex_idx == 0:
            continue

        raw_jump_pct = (
            sym_df.loc[ex_idx, "Close"] / sym_df.loc[ex_idx - 1, "Close"] - 1.0
        ) * 100.0
        adj_jump_pct = float(sym_df.loc[ex_idx, "Adj_Diff_Pct"])
        expected_diff_pct = float(sym_df.loc[ex_idx, "Diff_Pct"])

        # Raw tape shows steep book-closure price drop, while adjusted return matches true Diff_Pct
        assert raw_jump_pct < -5.0, f"Expected raw BC drop for {row.Symbol}, got {raw_jump_pct:.2f}%"
        assert abs(adj_jump_pct - expected_diff_pct) < 0.25, (
            f"CorporateActionAdjuster mismatch on {row.Symbol} {row.Book_Closure_Date}: "
            f"adj={adj_jump_pct:.4f}% vs true={expected_diff_pct:.4f}%"
        )

    # Verify SQLite relational tables are populated cleanly
    db = DatabaseManager(settings.database_url)
    with db.session() as sess:
        assert len(sess.scalars(select(ScripMetadata)).all()) >= 25
        assert len(sess.scalars(select(CorporateActionRecord)).all()) >= 5
        assert len(sess.scalars(select(FundamentalRecord)).all()) > 50
        assert len(sess.scalars(select(NRBMacroRecord)).all()) > 10
        assert len(sess.scalars(select(LiquiditySnapshot)).all()) == summary.total_scrips_count

    # Verify embedded Smart Money whale accumulation signal is detectable in daily broker flows
    broker_df = store.read(ParquetStore.FLOORSHEET_DAILY_BROKER)
    whale_flows = broker_df.loc[broker_df["Broker_ID"].isin(LEAD_WHALES)]
    assert not whale_flows.empty
    assert whale_flows["Net_Qty"].max() > 5_000


def test_2026_nepse_regulatory_regime_transitions() -> None:
    from config.nepse_rules import (
        get_cgt_rule,
        get_preopen_limit,
        get_stock_circuit_limit,
        is_nepse_trading_weekday,
    )

    # Trading week transition on April 6, 2026:
    # 2026-04-05 (Sun) -> trading day under legacy Sun-Thu
    # 2026-04-03 (Fri) -> closed under legacy Sun-Thu
    # 2026-04-10 (Fri) -> trading day under post-April 6 Mon-Fri
    # 2026-04-12 (Sun) -> closed under post-April 6 Mon-Fri
    assert is_nepse_trading_weekday(date(2026, 4, 5)) is True
    assert is_nepse_trading_weekday(date(2026, 4, 3)) is False
    assert is_nepse_trading_weekday(date(2026, 4, 10)) is True
    assert is_nepse_trading_weekday(date(2026, 4, 12)) is False

    # Circuit band transition on April 20, 2026: ±10% (pre-open ±2%) -> ±15% (pre-open ±5%)
    assert get_stock_circuit_limit(date(2026, 4, 17)) == pytest.approx(0.10)
    assert get_preopen_limit(date(2026, 4, 17)) == pytest.approx(0.02)
    assert get_stock_circuit_limit(date(2026, 4, 20)) == pytest.approx(0.15)
    assert get_preopen_limit(date(2026, 4, 20)) == pytest.approx(0.05)

    # CGT transition on Sept 22, 2026: 5%/7.5% -> 3.75%/5.0%, institutional 10%, SEBON 0.015%, DP 25
    pre_cgt = get_cgt_rule(date(2026, 9, 21))
    post_cgt = get_cgt_rule(date(2026, 9, 22))
    assert pre_cgt.individual_long_term_rate == pytest.approx(0.05)
    assert pre_cgt.individual_short_term_rate == pytest.approx(0.075)
    assert post_cgt.individual_long_term_rate == pytest.approx(0.0375)
    assert post_cgt.individual_short_term_rate == pytest.approx(0.05)
    assert post_cgt.institutional_rate == pytest.approx(0.10)
    assert post_cgt.sebon_fee_rate == pytest.approx(0.00015)
    assert post_cgt.dp_fee_npr == pytest.approx(25.0)

    # OHLCV ingestor accepts +14.5% on a post-April 20 Friday, rejects Sunday & +16%
    mixed = pd.DataFrame(
        [
            # Valid post-reform Friday with +14.5% move (legal under ±15%)
            {
                "Date": "2026-04-24",  # Friday
                "Symbol": "UPPER",
                "Sector": "HYDROPOWER",
                "Open": 200.0,
                "High": 229.0,
                "Low": 200.0,
                "Close": 229.0,
                "Volume": 100_000,
                "Turnover": 22_900_000.0,
                "Diff_Pct": 14.5,
            },
            # Invalid: post-reform Sunday (closed!)
            {
                "Date": "2026-04-26",  # Sunday
                "Symbol": "UPPER",
                "Sector": "HYDROPOWER",
                "Open": 229.0,
                "High": 231.0,
                "Low": 228.0,
                "Close": 230.0,
                "Volume": 10_000,
                "Turnover": 2_300_000.0,
                "Diff_Pct": 0.43,
            },
            # Invalid: post-reform +16% breaches ±15%
            {
                "Date": "2026-04-27",  # Monday
                "Symbol": "UPPER",
                "Sector": "HYDROPOWER",
                "Open": 229.0,
                "High": 265.64,
                "Low": 229.0,
                "Close": 265.64,
                "Volume": 10_000,
                "Turnover": 2_656_400.0,
                "Diff_Pct": 16.0,
            },
        ]
    )
    res = OHLCVIngestor(strict_trading_days=True).validate_and_clean(mixed)
    assert res.rows_ingested == 1
    assert res.rows_rejected == 2

    # Index circuit breaker evaluation: 4.5% pre-reform = HALT_20M; 4.5% post-reform = NONE;
    # 5.2% post-reform = HALT_15M; 8.1% post-reform = HALT_DAY
    idx_df = pd.DataFrame(
        [
            {"Date": "2025-05-04", "Symbol": "NEPSE", "Diff_Pct": 4.5},
            {"Date": "2026-04-24", "Symbol": "NEPSE", "Diff_Pct": 4.5},
            {"Date": "2026-04-27", "Symbol": "NEPSE", "Diff_Pct": 5.2},
            {"Date": "2026-04-28", "Symbol": "NEPSE", "Diff_Pct": -8.1},
        ]
    )
    eval_idx = NepseLiquidityEngine.evaluate_index_circuit_breakers(idx_df)
    assert list(eval_idx["Index_Circuit_Status"]) == [
        "HALT_20M",
        "NONE",
        "HALT_15M",
        "HALT_DAY",
    ]

