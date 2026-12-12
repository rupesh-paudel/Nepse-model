"""FastAPI TestClient Integration Tests for Phase 5 Quantitative Backend Endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.dependencies import NepseDataService, get_data_service
from api.main import create_app
from config.settings import Settings


@pytest.fixture(scope="module")
def client() -> TestClient:
    app = create_app()
    return TestClient(app)


def test_health_endpoint(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_market_regime_and_2026_rules_endpoint(client: TestClient) -> None:
    res = client.get("/api/market/regime")
    assert res.status_code == 200
    body = res.json()

    assert body["regime"] in {"BULL", "BEAR", "SIDEWAYS"}
    assert body["nepse_index"] > 0.0

    # Verify live late-2026 regulatory rules active on latest dataset date (Nov 2026)
    reg = body["regulatory_status"]
    assert reg["stock_daily_limit_pct"] == pytest.approx(15.0)
    assert reg["preopen_limit_pct"] == pytest.approx(5.0)
    assert reg["individual_cgt_long_term_pct"] == pytest.approx(3.75)
    assert reg["individual_cgt_short_term_pct"] == pytest.approx(5.0)
    assert reg["sebon_fee_pct"] == pytest.approx(0.015)
    assert reg["dp_fee_npr"] == pytest.approx(25.0)
    assert "Mon–Fri" in reg["trading_week"]

    # Verify NRB Macro snapshot & sector sub-indices in heatmap
    assert body["nrb_macro"]["cd_ratio"] > 50.0
    assert len(body["sector_heatmap"]) >= 8
    quadrants = {s["rotation_quadrant"] for s in body["sector_heatmap"]}
    assert quadrants.issubset({"LEADING", "IMPROVING", "WEAKENING", "LAGGING"})


def test_signals_screener_filtering_and_calibration(client: TestClient) -> None:
    res_liq = client.get("/api/signals", params={"liquid_only": True})
    assert res_liq.status_code == 200
    body = res_liq.json()
    assert body["total_count"] >= 15

    symbols = {s["symbol"] for s in body["signals"]}
    assert "NABIL" in symbols
    assert all(s["passes_liquidity_filter"] is True for s in body["signals"])

    # Verify calibrated probabilities sum to 1.0 and SHAP drivers exist
    sample = body["signals"][0]
    prob_sum = sample["prob_bullish"] + sample["prob_neutral"] + sample["prob_bearish"]
    assert prob_sum == pytest.approx(1.0, abs=1e-3)
    assert len(sample["top_shap_drivers"]) == 5

    # Sector filtering works accurately
    res_bank = client.get("/api/signals", params={"sector": "BANKING", "liquid_only": True})
    assert res_bank.status_code == 200
    bank_sigs = res_bank.json()["signals"]
    assert len(bank_sigs) >= 3
    assert all(s["sector"] == "BANKING" for s in bank_sigs)


def test_scrip_deep_dive_ohlcv_sr_and_shap(client: TestClient) -> None:
    res = client.get("/api/scrip/NABIL", params={"lookback_days": 90})
    assert res.status_code == 200
    body = res.json()

    assert body["symbol"] == "NABIL"
    assert body["sector"] == "BANKING"
    assert len(body["ohlcv"]) == 90
    assert len(body["shap_drivers"]) == 5
    assert len(body["broker_flow_history"]) > 30

    sr = body["support_resistance"]
    assert sr["predicted_resistance_5d"] > sr["predicted_support_5d"]
    assert sr["active_upper_circuit_price"] > sr["active_lower_circuit_price"]

    # Commercial bank is identified as BFI with real fundamentals populated
    assert body["fundamentals"]["is_bfi"] is True
    assert body["fundamentals"]["eps"] is not None

    # Unknown scrip returns 404 cleanly
    res_404 = client.get("/api/scrip/UNKNOWN_SCRIP_XYZ")
    assert res_404.status_code == 404


def test_interactive_backtest_simulation_endpoint(client: TestClient) -> None:
    res_strict = client.post(
        "/api/backtest/simulate",
        json={
            "min_conviction": 70.0,
            "max_positions": 5,
            "initial_capital": 1_000_000.0,
        },
    )
    assert res_strict.status_code == 200
    b70 = res_strict.json()
    assert len(b70["equity_curve"]) >= 60
    assert b70["initial_capital_npr"] == pytest.approx(1_000_000.0)

    # Lowering conviction threshold to 50 stays valid and executes >= as many trades
    res_active = client.post(
        "/api/backtest/simulate",
        json={
            "min_conviction": 50.0,
            "max_positions": 5,
            "initial_capital": 1_000_000.0,
        },
    )
    assert res_active.status_code == 200
    b50 = res_active.json()
    assert b50["total_trades"] >= b70["total_trades"]

    # Out-of-range conviction fails Pydantic validation with 422
    res_bad = client.post(
        "/api/backtest/simulate",
        json={"min_conviction": 10.0, "max_positions": 5, "initial_capital": 1_000_000.0},
    )
    assert res_bad.status_code == 422


def test_csv_upload_validation_and_persistence(tmp_path: Path) -> None:
    # Override NepseDataService to isolate upload writes inside tmp_path
    app = create_app()
    iso_settings = Settings(
        raw_data_dir=tmp_path / "raw",
        processed_data_dir=Path("data/processed"),
    )
    iso_service = NepseDataService(settings=iso_settings)
    app.dependency_overrides[get_data_service] = lambda: iso_service
    iso_client = TestClient(app)

    # 1. Valid OHLCV CSV upload (schema validated & saved without mutating repo data/)
    csv_body = (
        "Date,Symbol,Sector,Open,High,Low,Close,Volume,Turnover,Diff_Pct\n"
        "2026-12-01,NABIL,BANKING,550,565,545,560,75000,42000000,1.82\n"
    ).encode("utf-8")

    res_ok = iso_client.post(
        "/api/ingest/upload-csv",
        files={"file": ("daily_ohlcv.csv", csv_body, "text/csv")},
        data={"dataset_type": "ohlcv", "trigger_pipeline": "false"},
    )
    assert res_ok.status_code == 200
    payload = res_ok.json()
    assert payload["status"] == "SUCCESS"
    assert payload["rows_uploaded"] == 1
    assert Path(payload["saved_path"]).exists()

    # 2. Missing required columns rejected cleanly with 422
    bad_csv = b"Date,Symbol,Close\n2026-12-01,NABIL,560\n"
    res_422 = iso_client.post(
        "/api/ingest/upload-csv",
        files={"file": ("bad.csv", bad_csv, "text/csv")},
        data={"dataset_type": "ohlcv", "trigger_pipeline": "false"},
    )
    assert res_422.status_code == 422

    # 3. Non-CSV file rejected with 400
    res_400 = iso_client.post(
        "/api/ingest/upload-csv",
        files={"file": ("notes.txt", b"hello", "text/plain")},
        data={"dataset_type": "ohlcv", "trigger_pipeline": "false"},
    )
    assert res_400.status_code == 400
