"""Interactive Scrip Deep-Dive Route (Adjusted OHLCV, Predicted S/R Bands & TreeSHAP)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
import pandas as pd

from api.dependencies import NepseDataService, get_data_service
from api.models import (
    BrokerFlowPointModel,
    FundamentalsSnapshotModel,
    OHLCVBarModel,
    ScripDeepDiveResponse,
    SupportResistanceModel,
)
from api.routes.signals import row_to_signal_item
from config.nepse_rules import get_stock_circuit_limit
from data_pipeline.database import ParquetStore

router = APIRouter(prefix="/api/scrip", tags=["Scrip Deep-Dive"])


@router.get("/{symbol}", response_model=ScripDeepDiveResponse)
def get_scrip_deep_dive(
    symbol: str,
    lookback_days: int = Query(default=180, ge=30, le=900),
    service: NepseDataService = Depends(get_data_service),
) -> ScripDeepDiveResponse:
    """Return adjusted OHLCV, predicted 5D S/R price bands, broker flow & Top-5 TreeSHAP drivers."""
    sym_upper = symbol.strip().upper()
    try:
        features_df = service.read_parquet(ParquetStore.FEATURES_MATRIX)
        live_signals = service.get_latest_live_signals()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    sig_matches = live_signals.loc[live_signals["Symbol"] == sym_upper]
    if sig_matches.empty:
        raise HTTPException(status_code=404, detail=f"Scrip {sym_upper!r} not found")

    sig_row = sig_matches.iloc[0]
    signal_item = row_to_signal_item(sig_row)

    sym_hist = (
        features_df.loc[features_df["Symbol"] == sym_upper]
        .sort_values("Date")
        .tail(lookback_days)
        .reset_index(drop=True)
    )
    if sym_hist.empty:
        raise HTTPException(status_code=404, detail=f"No OHLCV history for {sym_upper!r}")

    latest_bar = sym_hist.iloc[-1]
    latest_dt = pd.Timestamp(latest_bar["Date"]).date()
    ltp = float(latest_bar["Adj_Close"])
    active_lim = get_stock_circuit_limit(latest_dt)

    # Predicted 5-day support & resistance envelopes derived from calibrated range
    pred_sup = round(ltp * (1.0 + float(sig_row["Expected_Ret_Low"])), 2)
    pred_res = round(ltp * (1.0 + float(sig_row["Expected_Ret_High"])), 2)

    recent_20 = sym_hist.tail(20)
    tech_res = round(float(recent_20["Adj_High"].max()), 2)
    tech_sup = round(float(recent_20["Adj_Low"].min()), 2)
    pivot = round(
        (float(latest_bar["Adj_High"]) + float(latest_bar["Adj_Low"]) + ltp) / 3.0,
        2,
    )

    sr_model = SupportResistanceModel(
        predicted_resistance_5d=pred_res,
        predicted_support_5d=pred_sup,
        technical_resistance_20d=tech_res,
        technical_support_20d=tech_sup,
        pivot_level=pivot,
        active_upper_circuit_price=round(ltp * (1.0 + active_lim), 2),
        active_lower_circuit_price=round(ltp * (1.0 - active_lim), 2),
    )

    def _opt_float(val: object) -> float | None:
        return round(float(val), 2) if pd.notna(val) else None

    is_bfi = bool(float(latest_bar.get("Is_BFI", 0.0)) > 0.5)
    fundamentals = FundamentalsSnapshotModel(
        eps=_opt_float(latest_bar.get("Fund_EPS")),
        live_pe_ratio=_opt_float(latest_bar.get("Live_PE_Ratio")),
        live_pb_ratio=_opt_float(latest_bar.get("Live_PB_Ratio")),
        book_value=_opt_float(latest_bar.get("Fund_Book_Value")),
        paid_up_capital_cr=_opt_float(latest_bar.get("Fund_Paid_Up_Capital_Cr")),
        npl_pct=_opt_float(latest_bar.get("Fund_NPL_Pct")) if is_bfi else None,
        is_bfi=is_bfi,
    )

    ohlcv_bars = [
        OHLCVBarModel(
            time=pd.Timestamp(r.Date).date().isoformat(),
            open=round(float(r.Adj_Open), 2),
            high=round(float(r.Adj_High), 2),
            low=round(float(r.Adj_Low), 2),
            close=round(float(r.Adj_Close), 2),
            volume=round(float(r.Adj_Volume), 0),
            diff_pct=round(float(r.Adj_Diff_Pct), 2),
            is_circuit_locked=bool(r.Is_Circuit_Locked),
        )
        for r in sym_hist.itertuples(index=False)
    ]

    broker_hist = [
        BrokerFlowPointModel(
            date=pd.Timestamp(r.Date).date().isoformat(),
            whale_net_accum_5d=round(float(r.Whale_Net_Accum_5D) * 100.0, 2),
            whale_net_accum_15d=round(float(r.Whale_Net_Accum_15D) * 100.0, 2),
            broker_conc_ratio_5d=round(float(r.Broker_Concentration_Ratio_5D), 2),
            smart_money_status=str(r.Smart_Money_Status),
        )
        for r in sym_hist.tail(60).itertuples(index=False)
    ]

    return ScripDeepDiveResponse(
        symbol=sym_upper,
        sector=signal_item.sector,
        as_of_date=latest_dt.isoformat(),
        signal=signal_item,
        support_resistance=sr_model,
        fundamentals=fundamentals,
        shap_drivers=signal_item.top_shap_drivers,
        ohlcv=ohlcv_bars,
        broker_flow_history=broker_hist,
    )
