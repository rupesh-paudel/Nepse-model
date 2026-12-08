"""Unit tests for NEPSE CorporateActionAdjuster mathematical correctness."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_pipeline.corporate_actions import CorporateActionAdjuster, parse_right_ratio


def _make_price_series(
    symbol: str,
    dates: list[str],
    closes: list[float],
    volumes: list[float] | None = None,
) -> pd.DataFrame:
    vols = volumes if volumes is not None else [10_000.0] * len(dates)
    return pd.DataFrame(
        {
            "Date": dates,
            "Symbol": [symbol] * len(dates),
            "Sector": ["BANKING"] * len(dates),
            "Open": closes,
            "High": [c * 1.01 for c in closes],
            "Low": [c * 0.99 for c in closes],
            "Close": closes,
            "Volume": vols,
            "Turnover": [c * v for c, v in zip(closes, vols)],
            "Diff_Pct": [0.0] * len(dates),
        }
    )


def test_parse_right_ratio_nepse_conventions() -> None:
    assert parse_right_ratio("1:1") == pytest.approx(1.0)
    assert parse_right_ratio("2:1") == pytest.approx(0.5)
    assert parse_right_ratio("1:0.5") == pytest.approx(0.5)
    assert parse_right_ratio("10:3") == pytest.approx(0.3)
    assert parse_right_ratio("0:0") == 0.0
    assert parse_right_ratio("") == 0.0
    assert parse_right_ratio(None) == 0.0

    with pytest.raises(ValueError):
        parse_right_ratio("0:1")
    with pytest.raises(ValueError):
        parse_right_ratio("invalid")


def test_pure_bonus_share_eliminates_book_closure_drop() -> None:
    # 20% bonus share: P_cum = 600 -> theoretical P_ex = 600 / 1.2 = 500
    # On book closure date, stock trades up +2% from adjusted base (500 -> 510)
    ohlcv = _make_price_series(
        symbol="SHIVM",
        dates=["2024-11-14", "2024-11-17", "2024-11-18", "2024-11-19"],
        closes=[588.0, 600.0, 510.0, 520.2],
        volumes=[10_000.0, 10_000.0, 12_000.0, 12_000.0],
    )
    actions = pd.DataFrame(
        [
            {
                "Symbol": "SHIVM",
                "Book_Closure_Date": "2024-11-18",
                "Bonus_Pct": 20.0,
                "Right_Pct": 0.0,
                "Right_Ratio": "0:0",
                "Cash_Dividend_Pct": 0.0,
            }
        ]
    )

    adjuster = CorporateActionAdjuster()
    adj = adjuster.adjust(ohlcv, actions)

    # Pre-BC close 600 -> adjusted 500; post-BC close stays 510
    assert adj.loc[0, "Adj_Close"] == pytest.approx(490.0, abs=1e-3)
    assert adj.loc[1, "Adj_Close"] == pytest.approx(500.0, abs=1e-3)
    assert adj.loc[2, "Adj_Close"] == pytest.approx(510.0, abs=1e-3)
    assert adj.loc[3, "Adj_Close"] == pytest.approx(520.2, abs=1e-3)

    # Artificial -15% unadjusted drop disappears -> true +2.0% economic return restored!
    assert adj.loc[2, "Adj_Diff_Pct"] == pytest.approx(2.0, abs=1e-3)
    # Volume scales by 1.2x so pre-BC turnover is invariant
    assert adj.loc[1, "Adj_Volume"] == pytest.approx(12_000.0, abs=1e-2)
    assert adj.loc[1, "Adj_Close"] * adj.loc[1, "Adj_Volume"] == pytest.approx(
        ohlcv.loc[1, "Close"] * ohlcv.loc[1, "Volume"], rel=1e-5
    )


def test_right_share_par_value_adjustment() -> None:
    # 1:1 (100%) right share at par Rs. 100: P_cum = 300 -> P_ex = (300 + 100) / 2 = 200
    ohlcv = _make_price_series(
        symbol="UPPER",
        dates=["2025-02-09", "2025-02-10", "2025-02-11"],
        closes=[300.0, 204.0, 208.08],
    )
    actions = pd.DataFrame(
        [
            {
                "Symbol": "UPPER",
                "Book_Closure_Date": "2025-02-10",
                "Bonus_Pct": 0.0,
                "Right_Pct": 0.0,
                "Right_Ratio": "1:1",  # Verifies Right_Ratio fallback parsing
                "Cash_Dividend_Pct": 0.0,
            }
        ]
    )

    adjuster = CorporateActionAdjuster(par_value=100.0)
    adj = adjuster.adjust(ohlcv, actions)

    assert adj.loc[0, "Adj_Close"] == pytest.approx(200.0, abs=1e-3)
    assert adj.loc[1, "Adj_Close"] == pytest.approx(204.0, abs=1e-3)
    assert adj.loc[1, "Adj_Diff_Pct"] == pytest.approx(2.0, abs=1e-3)
    assert adj.loc[0, "Adj_Volume"] == pytest.approx(20_000.0, abs=1e-2)


def test_combined_bonus_and_cash_dividend() -> None:
    # 12% Bonus + 15% Cash (Rs. 15 on Rs. 100 par) at P_cum = 600:
    # P_ex = (600 - 15) / 1.12 = 522.321428...
    ohlcv = _make_price_series(
        symbol="NABIL",
        dates=["2024-12-12", "2024-12-15"],
        closes=[600.0, 522.3214],
    )
    actions = pd.DataFrame(
        [
            {
                "Symbol": "NABIL",
                "Book_Closure_Date": "2024-12-15",
                "Bonus_Pct": 12.0,
                "Right_Pct": 0.0,
                "Right_Ratio": "0:0",
                "Cash_Dividend_Pct": 15.0,
            }
        ]
    )

    adjuster = CorporateActionAdjuster(par_value=100.0, adjust_cash_dividend=True)
    adj = adjuster.adjust(ohlcv, actions)

    expected_ex = (600.0 - 15.0) / 1.12
    assert adj.loc[0, "Adj_Close"] == pytest.approx(expected_ex, abs=1e-3)
    assert adj.loc[1, "Adj_Diff_Pct"] == pytest.approx(0.0, abs=1e-2)
    # Cash dividend does NOT dilute share count -> dilution = 1.12x only
    assert adj.loc[0, "Share_Dilution_Factor"] == pytest.approx(1.12, abs=1e-6)


def test_multiple_sequential_corporate_actions_compound_multiplicatively() -> None:
    # Event 1 (2024-12-15): 25% bonus -> k1 = 0.80 (P_cum=500 -> 400)
    # Event 2 (2025-12-14): 10% bonus -> k2 = 1/1.10 (P_cum=440 -> 400)
    # Dates before Event 1 must receive k1 * k2; between Event 1 and 2 receive k2; after Event 2 receive 1.0
    ohlcv = _make_price_series(
        symbol="NABIL",
        dates=["2024-12-12", "2024-12-15", "2025-12-11", "2025-12-14"],
        closes=[500.0, 400.0, 440.0, 400.0],
    )
    actions = pd.DataFrame(
        [
            {
                "Symbol": "NABIL",
                "Book_Closure_Date": "2024-12-15",
                "Bonus_Pct": 25.0,
                "Right_Pct": 0.0,
                "Right_Ratio": "0:0",
                "Cash_Dividend_Pct": 0.0,
            },
            {
                "Symbol": "NABIL",
                "Book_Closure_Date": "2025-12-14",
                "Bonus_Pct": 10.0,
                "Right_Pct": 0.0,
                "Right_Ratio": "0:0",
                "Cash_Dividend_Pct": 0.0,
            },
        ]
    )

    adjuster = CorporateActionAdjuster()
    adj = adjuster.adjust(ohlcv, actions)

    k1 = 1.0 / 1.25
    k2 = 1.0 / 1.10
    assert adj.loc[0, "Adj_Factor"] == pytest.approx(k1 * k2, abs=1e-6)
    assert adj.loc[1, "Adj_Factor"] == pytest.approx(k2, abs=1e-6)
    assert adj.loc[2, "Adj_Factor"] == pytest.approx(k2, abs=1e-6)
    assert adj.loc[3, "Adj_Factor"] == pytest.approx(1.0, abs=1e-6)

    # Zero artificial return jumps on both book-closure dates
    assert adj.loc[1, "Adj_Diff_Pct"] == pytest.approx(0.0, abs=1e-3)
    assert adj.loc[3, "Adj_Diff_Pct"] == pytest.approx(0.0, abs=1e-3)
    assert len(adjuster.audit_events) == 2


def test_weekend_book_closure_date_adjusts_prior_thursday() -> None:
    # 2024-11-15 is a Friday (NEPSE closed); Thursday 2024-11-14 is last cum day, Sunday 2024-11-17 is ex day
    ohlcv = _make_price_series(
        symbol="GBIME",
        dates=["2024-11-14", "2024-11-17"],
        closes=[220.0, 200.0],
    )
    actions = pd.DataFrame(
        [
            {
                "Symbol": "GBIME",
                "Book_Closure_Date": "2024-11-15",
                "Bonus_Pct": 10.0,
                "Right_Pct": 0.0,
                "Right_Ratio": "0:0",
                "Cash_Dividend_Pct": 0.0,
            }
        ]
    )

    adjuster = CorporateActionAdjuster()
    adj = adjuster.adjust(ohlcv, actions)

    assert adj.loc[0, "Adj_Close"] == pytest.approx(200.0, abs=1e-3)
    assert adj.loc[1, "Adj_Diff_Pct"] == pytest.approx(0.0, abs=1e-3)
