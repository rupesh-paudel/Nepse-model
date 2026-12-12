"""Tests for Per-Stock NEPSE Parameter Optimizer & Everyday Investor Advisor API."""

from __future__ import annotations

from datetime import date

from fastapi.testclient import TestClient

from api.main import create_app
from backtest.stock_optimizer import (
    PerStockParameterOptimizer,
    calculate_investment_plan,
)
from config.settings import get_settings


def test_stock_optimal_profiles_differ_across_stocks() -> None:
    """Different stocks should receive tailored parameters based on historical data."""
    profiles = PerStockParameterOptimizer.load_profiles(get_settings().processed_data_dir)
    assert len(profiles) >= 15

    # Every non-investable (illiquid) stock must get 0% allocation & HIGH risk
    illiquid = [p for p in profiles.values() if not p.is_investable]
    assert len(illiquid) >= 1
    for p in illiquid:
        assert p.recommended_max_allocation_pct == 0.0
        assert p.risk_level == "HIGH"

    # Across liquid stocks, optimizer should select varied stop-losses, targets & hold days
    liquid = [p for p in profiles.values() if p.is_investable]
    assert len({p.stop_loss_pct for p in liquid}) >= 2
    assert len({p.take_profit_pct for p in liquid}) >= 2
    assert len({p.target_hold_days for p in liquid}) >= 2


def test_investment_plan_calculator_applies_nepse_fees_and_warnings() -> None:
    """NPR calculator must apply SEBON brokerage, SEBON fee, DP fee, WACC & CGT."""
    plan = calculate_investment_plan(
        symbol="NABIL",
        budget_npr=100_000.0,
        entry_price=400.0,
        target_price=440.0,
        stop_loss_price=380.0,
        hold_trading_days=5,
        as_of_date=date(2026, 11, 20),
    )
    assert plan.shares > 0
    assert plan.actual_invested_npr <= 100_000.0
    assert plan.buy_dp_npr == 25.0
    assert plan.buy_brokerage_npr > 0.0
    assert plan.buy_sebon_npr > 0.0
    assert plan.wacc_per_share > plan.entry_price
    assert plan.expected_net_profit_npr > 0.0
    assert plan.cgt_at_target_npr > 0.0
    assert plan.max_loss_npr < 0.0
    assert plan.small_ticket_warning is False

    # Small order (< Rs. 25,000) should trigger friendly DP-fee warning
    small_plan = calculate_investment_plan(
        symbol="NABIL",
        budget_npr=10_000.0,
        entry_price=400.0,
        target_price=440.0,
        stop_loss_price=380.0,
        hold_trading_days=5,
        as_of_date=date(2026, 11, 20),
    )
    assert small_plan.small_ticket_warning is True
    assert small_plan.warning_message is not None


def test_advisor_api_endpoints() -> None:
    """Advisor overview, stock detail, and calculator routes return plain-English payloads."""
    client = TestClient(create_app())

    ov_resp = client.get("/api/advisor/overview")
    assert ov_resp.status_code == 200
    ov = ov_resp.json()
    assert ov["data_source"] == "LIVE_NEPSE"
    assert ov["market_mood"]["nepse_index"] > 2000.0
    assert ov["market_mood"]["mood"] in {"BULL", "SIDEWAYS", "BEAR"}
    assert len(ov["stocks"]) >= 15
    assert ov["buy_count"] + ov["watch_count"] + ov["avoid_count"] == len(ov["stocks"])

    # Verify plain-English reasons never leak raw snake_case ML feature names
    first_stock = ov["stocks"][0]
    assert first_stock["action"] in {"BUY", "WATCH", "AVOID"}
    assert len(first_stock["reasons"]) >= 1
    for r in first_stock["reasons"]:
        assert "_" not in r["text"]

    # Stock detail endpoint
    sym = first_stock["symbol"]
    det_resp = client.get(f"/api/advisor/stock/{sym}?lookback_days=60")
    assert det_resp.status_code == 200
    det = det_resp.json()
    assert det["stock"]["symbol"] == sym
    assert len(det["price_history"]) > 0
    assert det["active_upper_circuit"] > det["stock"]["current_price"]
    assert det["active_lower_circuit"] < det["stock"]["current_price"]

    # Calculator endpoint
    calc_resp = client.post(
        "/api/advisor/calculate",
        json={"symbol": sym, "budget_npr": 100_000.0},
    )
    assert calc_resp.status_code == 200
    calc = calc_resp.json()
    assert calc["symbol"] == sym
    assert calc["shares"] > 0
    assert calc["expected_net_profit_npr"] > 0.0
    assert calc["max_loss_npr"] < 0.0
