"""Unit & Zero-Lookahead Verification Tests for Phase 2 NEPSE Feature Engineering."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from data_pipeline.database import ParquetStore
from features.broker_flow import compute_broker_flow_features
from features.macro_calendar import (
    add_bikram_sambat_calendar_features,
    join_point_in_time_fundamentals,
    join_point_in_time_nrb_macro,
)
from features.pipeline import ALL_FEATURE_COLUMNS, FeaturePipeline
from features.relative_strength import compute_relative_strength_features
from features.targets import generate_forward_targets
from features.technical import compute_technical_features


def test_technical_indicators_exact_behavior() -> None:
    # Monotonic uptrend of 40 bars with a 5x volume shock on the final bar
    dates = pd.bdate_range("2025-01-01", periods=40)
    closes = 500.0 * np.power(1.012, np.arange(40))
    vols = np.full(40, 10_000.0)
    vols[-1] = 50_000.0

    df = pd.DataFrame(
        {
            "Date": dates,
            "Symbol": ["NABIL"] * 40,
            "Sector": ["BANKING"] * 40,
            "Adj_Open": closes * 0.998,
            "Adj_High": closes * 1.008,
            "Adj_Low": closes * 0.992,
            "Adj_Close": closes,
            "Adj_Volume": vols,
            "Turnover": closes * vols,
        }
    )

    out = compute_technical_features(df)
    last = out.iloc[-1]

    # Strong monotonic uptrend -> RSI near 100, positive MACD, positive OBV slope
    assert 90.0 <= last["RSI_14"] <= 100.0
    assert last["MACD"] > 0.0
    assert last["BB_Width_20"] > 0.0
    assert last["Norm_ATR_14"] > 0.0
    assert last["OBV_Slope_10"] > 0.0
    # Final bar volume is 50k vs SMA_20(19*10k + 50k)/20 = 12k -> shock ratio = 50/12 = 4.1667
    assert last["Volume_Shock_Ratio"] == pytest.approx(50_000.0 / 12_000.0, rel=1e-4)


def test_relative_strength_excess_return_math() -> None:
    dates = pd.date_range("2025-01-05", periods=25, freq="D")
    # Scrip rises +1% per day, Sector rises +0.5% per day, NEPSE flat 0%
    eq = pd.DataFrame(
        {
            "Date": dates,
            "Symbol": ["NABIL"] * 25,
            "Sector": ["BANKING"] * 25,
            "Adj_Close": 500.0 * np.power(1.01, np.arange(25)),
        }
    )
    idx = pd.concat(
        [
            pd.DataFrame(
                {
                    "Date": dates,
                    "Symbol": ["BANKING"] * 25,
                    "Close": 1000.0 * np.power(1.005, np.arange(25)),
                }
            ),
            pd.DataFrame(
                {
                    "Date": dates,
                    "Symbol": ["NEPSE"] * 25,
                    "Close": np.full(25, 2000.0),
                }
            ),
        ],
        ignore_index=True,
    )

    out = compute_relative_strength_features(eq, idx)
    expected_scrip_5d = 1.01**5 - 1.0
    expected_sector_5d = 1.005**5 - 1.0
    expected_scrip_20d = 1.01**20 - 1.0

    assert out.iloc[-1]["RS_Sector_5D"] == pytest.approx(
        expected_scrip_5d - expected_sector_5d, abs=1e-8
    )
    assert out.iloc[-1]["RS_NEPSE_20D"] == pytest.approx(expected_scrip_20d, abs=1e-8)
    assert out.iloc[-1]["Sector_RS_NEPSE_20D"] == pytest.approx(1.005**20 - 1.0, abs=1e-8)


def test_broker_flow_whale_accumulation_and_concentration_ratio() -> None:
    dates = pd.date_range("2025-03-02", periods=6, freq="D")
    eq = pd.DataFrame(
        {
            "Date": dates,
            "Symbol": ["SHIVM"] * 6,
            "Turnover": [1_000_000.0] * 6,
        }
    )
    # On every day, Broker 58 buys 1,000 shares (Rs. 500,000) while 10 retail brokers sell 100 shares each
    broker_rows = []
    for d in dates:
        broker_rows.append(
            {
                "Date": d,
                "Symbol": "SHIVM",
                "Broker_ID": 58,
                "Buy_Qty": 1000,
                "Buy_Amount": 500_000.0,
                "Sell_Qty": 0,
                "Sell_Amount": 0.0,
                "Net_Qty": 1000,
                "Net_Amount": 500_000.0,
            }
        )
        for retail_b in range(1, 11):
            broker_rows.append(
                {
                    "Date": d,
                    "Symbol": "SHIVM",
                    "Broker_ID": retail_b,
                    "Buy_Qty": 0,
                    "Buy_Amount": 0.0,
                    "Sell_Qty": 100,
                    "Sell_Amount": 50_000.0,
                    "Net_Qty": -100,
                    "Net_Amount": -50_000.0,
                }
            )
    bf = pd.DataFrame(broker_rows)

    out = compute_broker_flow_features(eq, bf)
    last = out.iloc[-1]

    # Broker 58 bought 100% of floorsheet volume -> Net Whale Accum = 1.0
    # Top 5 buyers volume = 1000; Top 5 sellers volume = 5 * 100 = 500 -> Concentration Ratio ~ 2.0
    assert last["Lead_Whale_Net_Accum_5D"] == pytest.approx(1.0, abs=1e-4)
    assert last["Top5_Dyn_Buyer_Accum_5D"] == pytest.approx(1.0, abs=1e-4)
    assert last["Broker_Concentration_Ratio"] == pytest.approx(1000.0 / 501.0, rel=1e-3)
    assert last["Smart_Money_Status"] == "ACCUMULATION"


def test_bikram_sambat_calendar_and_strict_asof_joins() -> None:
    df = pd.DataFrame(
        {
            "Date": [
                "2025-07-10",  # Late Ashadh (fiscal year-end squeeze)
                "2025-07-20",  # Early Shrawan (new fiscal year + Q4 report window)
                "2025-10-15",  # Ashwin/Kartik Dashain-Tihar liquidity window
                "2026-04-20",  # Post-2026 ±15% regulatory regime launch date
            ],
            "Symbol": ["NABIL"] * 4,
            "Sector": ["BANKING"] * 4,
            "Close": [500.0, 510.0, 520.0, 530.0],
        }
    )
    cal = add_bikram_sambat_calendar_features(df)

    # Late Ashadh -> within 25 days of Ashadh end
    assert cal.loc[0, "Days_To_Ashadh_End"] <= 10
    assert cal.loc[0, "Is_Ashadh_Squeeze"] == 1.0
    # Early Shrawan -> full year (~360 days) until next Ashadh end + Q4 report window active
    assert cal.loc[1, "Days_To_Ashadh_End"] >= 350
    assert cal.loc[1, "Is_Quarterly_Report_Window"] == 1.0
    # Mid-October -> Dashain/Tihar window active
    assert cal.loc[2, "Is_Dashain_Tihar_Window"] == 1.0
    # Regime flag flips on 2026-04-20
    assert cal.loc[2, "Is_Post_2026_Regime"] == 0.0
    assert cal.loc[3, "Is_Post_2026_Regime"] == 1.0

    # Strict backward-only as-of fundamental join: filing on 2025-07-20 must NOT appear on 2025-07-10!
    fund = pd.DataFrame(
        [
            {
                "Date": "2025-07-20",
                "Symbol": "NABIL",
                "Sector": "BANKING",
                "EPS": 30.0,
                "PE_Ratio": 17.0,
                "Book_Value": 220.0,
                "Paid_Up_Capital": 27_000_000_000.0,
                "NPL_Pct": 2.9,
            }
        ]
    )
    joined = join_point_in_time_fundamentals(cal, fund)
    assert pd.isna(joined.loc[0, "Fund_EPS"])  # 2025-07-10 cannot see 2025-07-20 filing
    assert joined.loc[1, "Fund_EPS"] == pytest.approx(30.0)
    assert joined.loc[2, "Fund_EPS"] == pytest.approx(30.0)


def test_target_generation_and_liquidity_masking() -> None:
    dates = pd.date_range("2025-01-05", periods=10, freq="D")
    # 5D return on day 0: 530 / 500 - 1 = +6% -> BULLISH (2)
    # 5D return on day 1: 505 / 500 - 1 = +1% -> NEUTRAL (1)
    # 5D return on day 2: 470 / 500 - 1 = -6% -> BEARISH (0)
    closes = [500.0, 500.0, 500.0, 500.0, 500.0, 530.0, 505.0, 470.0, 480.0, 490.0]

    liquid_df = pd.DataFrame(
        {
            "Date": dates,
            "Symbol": ["NABIL"] * 10,
            "Adj_Close": closes,
            "Adj_High": [c * 1.01 for c in closes],
            "Adj_Low": [c * 0.99 for c in closes],
            "Liquidity_Score": [85.0] * 10,
            "Passes_Liquidity_Filter": [True] * 10,
        }
    )
    illiquid_df = liquid_df.copy()
    illiquid_df["Symbol"] = "NHPC"
    illiquid_df["Liquidity_Score"] = 22.0
    illiquid_df["Passes_Liquidity_Filter"] = False

    out = generate_forward_targets(
        pd.concat([liquid_df, illiquid_df], ignore_index=True),
        min_liquidity_score=40.0,
    )

    nabil = out.loc[out["Symbol"] == "NABIL"].reset_index(drop=True)
    nhpc = out.loc[out["Symbol"] == "NHPC"].reset_index(drop=True)

    assert nabil.loc[0, "Target_Class"] == 2.0
    assert nabil.loc[0, "Target_Label"] == "BULLISH"
    assert nabil.loc[1, "Target_Class"] == 1.0
    assert nabil.loc[1, "Target_Label"] == "NEUTRAL"
    assert nabil.loc[2, "Target_Class"] == 0.0
    assert nabil.loc[2, "Target_Label"] == "BEARISH"
    # Last 5 rows have no 5D forward close -> NaN and not trainable
    assert nabil.loc[5:, "Target_Class"].isna().all()
    assert (~nabil.loc[5:, "Is_Trainable_Row"]).all()

    # Illiquid scrip is completely masked out
    assert nhpc["Target_Class"].isna().all()
    assert (~nhpc["Is_Trainable_Row"]).all()


def test_zero_lookahead_bias_across_all_features() -> None:
    """CRITICAL ANTI-LEAKAGE TEST:
    Perturb ALL future OHLCV, Sector Index, Floorsheet, Fundamental, and NRB
    Macro observations strictly after cutoff date ``t0``, recompute the entire
    Phase 2 feature matrix, and prove bit-for-bit equality on EVERY input
    feature column for all rows at ``Date <= t0``.
    """
    store = ParquetStore()
    if not store.exists(ParquetStore.OHLCV_ADJUSTED):
        pytest.skip("Phase 1 processed Parquet datasets not generated yet")

    ohlcv_adj = store.read(ParquetStore.OHLCV_ADJUSTED)
    sector_idx = store.read(ParquetStore.SECTOR_INDICES)
    daily_broker = store.read(ParquetStore.FLOORSHEET_DAILY_BROKER)
    fundamentals = store.read(ParquetStore.FUNDAMENTALS)
    nrb_macro = store.read(ParquetStore.NRB_MACRO)

    unique_dates = np.sort(pd.to_datetime(ohlcv_adj["Date"]).dt.normalize().unique())
    cutoff = pd.Timestamp(unique_dates[len(unique_dates) // 2])
    pipeline = FeaturePipeline()

    # 1. Baseline feature matrix on unperturbed data
    baseline = pipeline.build_features_from_frames(
        ohlcv_adjusted_df=ohlcv_adj,
        sector_indices_df=sector_idx,
        daily_broker_df=daily_broker,
        fundamentals_df=fundamentals,
        nrb_macro_df=nrb_macro,
        include_targets=True,
    )

    # 2. Aggressively corrupt ALL future records strictly after cutoff (Date > t0)
    ohlcv_pert = ohlcv_adj.copy()
    f_ohlcv = pd.to_datetime(ohlcv_pert["Date"]) > cutoff
    for col in ("Open", "High", "Low", "Close", "Adj_Open", "Adj_High", "Adj_Low", "Adj_Close"):
        ohlcv_pert.loc[f_ohlcv, col] = ohlcv_pert.loc[f_ohlcv, col] * 4.5
    ohlcv_pert.loc[f_ohlcv, "Adj_Volume"] = ohlcv_pert.loc[f_ohlcv, "Adj_Volume"] * 9.0
    ohlcv_pert.loc[f_ohlcv, "Turnover"] = ohlcv_pert.loc[f_ohlcv, "Turnover"] * 40.0

    sector_pert = sector_idx.copy()
    f_sec = pd.to_datetime(sector_pert["Date"]) > cutoff
    sector_pert.loc[f_sec, "Close"] = sector_pert.loc[f_sec, "Close"] * 3.2

    broker_pert = daily_broker.copy()
    f_bf = pd.to_datetime(broker_pert["Date"]) > cutoff
    broker_pert.loc[f_bf, "Buy_Qty"] = broker_pert.loc[f_bf, "Buy_Qty"] * 15
    broker_pert.loc[f_bf, "Buy_Amount"] = broker_pert.loc[f_bf, "Buy_Amount"] * 15.0
    broker_pert.loc[f_bf, "Net_Amount"] = broker_pert.loc[f_bf, "Net_Amount"] * 15.0

    fund_pert = fundamentals.copy()
    f_fund = pd.to_datetime(fund_pert["Date"]) > cutoff
    fund_pert.loc[f_fund, "EPS"] = 999.0
    fund_pert.loc[f_fund, "Book_Value"] = 5000.0
    fund_pert.loc[f_fund, "NPL_Pct"] = 45.0

    macro_pert = nrb_macro.copy()
    f_mac = pd.to_datetime(macro_pert["Date"]) > cutoff
    macro_pert.loc[f_mac, "CD_Ratio"] = 99.5
    macro_pert.loc[f_mac, "Interbank_Rate"] = 24.0
    macro_pert.loc[f_mac, "Base_Rate"] = 19.0

    perturbed = pipeline.build_features_from_frames(
        ohlcv_adjusted_df=ohlcv_pert,
        sector_indices_df=sector_pert,
        daily_broker_df=broker_pert,
        fundamentals_df=fund_pert,
        nrb_macro_df=macro_pert,
        include_targets=True,
    )

    # 3. Slice strictly <= cutoff and assert IDENTICAL feature values across ALL feature columns
    cols_to_check = ["Date", "Symbol"] + list(ALL_FEATURE_COLUMNS)
    base_past = baseline.loc[baseline["Date"] <= cutoff, cols_to_check].reset_index(drop=True)
    pert_past = perturbed.loc[perturbed["Date"] <= cutoff, cols_to_check].reset_index(drop=True)

    assert len(base_past) > 1_000
    pd.testing.assert_frame_equal(
        base_past,
        pert_past,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )

    # 4. Sanity check: forward targets just before cutoff DID change (proving perturbation hit boundary)
    near_cutoff_base = baseline.loc[
        (baseline["Date"] <= cutoff) & (baseline["Date"] >= cutoff - pd.Timedelta(days=6)),
        "Target_Fwd_5D_Return",
    ]
    near_cutoff_pert = perturbed.loc[
        (perturbed["Date"] <= cutoff) & (perturbed["Date"] >= cutoff - pd.Timedelta(days=6)),
        "Target_Fwd_5D_Return",
    ]
    assert not np.allclose(
        near_cutoff_base.to_numpy(dtype=np.float64),
        near_cutoff_pert.to_numpy(dtype=np.float64),
        equal_nan=True,
    )
