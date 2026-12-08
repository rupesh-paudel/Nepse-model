"""Filterable High-Conviction NEPSE Signals Screener Route."""

from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
import pandas as pd

from api.dependencies import NepseDataService, get_data_service
from api.models import ShapDriverModel, SignalItemModel, SignalsResponse

router = APIRouter(prefix="/api", tags=["Signals"])


def row_to_signal_item(row: pd.Series) -> SignalItemModel:
    """Convert a scored signal DataFrame row into a typed ``SignalItemModel``."""
    raw_shap = row.get("Top_SHAP_Drivers_JSON", "[]")
    try:
        parsed_shap = json.loads(str(raw_shap)) if pd.notna(raw_shap) else []
    except json.JSONDecodeError:
        parsed_shap = []

    drivers = [
        ShapDriverModel(
            feature=str(d["feature"]),
            shap_value=float(d["shap_value"]),
            impact="POSITIVE" if str(d.get("impact", "POSITIVE")) == "POSITIVE" else "NEGATIVE",
        )
        for d in parsed_shap
    ]

    return SignalItemModel(
        symbol=str(row["Symbol"]),
        sector=str(row["Sector"]),
        as_of_date=pd.Timestamp(row["Date"]).date().isoformat(),
        current_ltp=round(float(row["Close"]), 2),
        diff_pct=round(float(row.get("Adj_Diff_Pct", row.get("Diff_Pct", 0.0))), 2),
        predicted_direction=str(row["Predicted_Label"]),  # type: ignore[arg-type]
        prob_bullish=round(float(row["Meta_Prob_Bull"]), 4),
        prob_neutral=round(float(row["Meta_Prob_Neut"]), 4),
        prob_bearish=round(float(row["Meta_Prob_Bear"]), 4),
        conviction_score=round(float(row["Conviction_Score"]), 2),
        model_agreement=round(float(row.get("Model_Agreement", 1.0)), 4),
        expected_ret_low_pct=round(float(row["Expected_Ret_Low"]) * 100.0, 2),
        expected_ret_high_pct=round(float(row["Expected_Ret_High"]) * 100.0, 2),
        whale_net_accum_5d=round(float(row.get("Whale_Net_Accum_5D", 0.0)) * 100.0, 2),
        whale_net_accum_15d=round(float(row.get("Whale_Net_Accum_15D", 0.0)) * 100.0, 2),
        broker_conc_ratio_5d=round(float(row.get("Broker_Concentration_Ratio_5D", 1.0)), 2),
        smart_money_status=str(row.get("Smart_Money_Status", "NEUTRAL")),
        liquidity_score=round(float(row.get("Liquidity_Score", 0.0)), 2),
        passes_liquidity_filter=bool(row.get("Passes_Liquidity_Filter", False)),
        is_circuit_locked=bool(row.get("Is_Circuit_Locked", False)),
        top_shap_drivers=drivers,
    )


@router.get("/signals", response_model=SignalsResponse)
def get_signals(
    min_conviction: float = Query(default=0.0, ge=0.0, le=100.0),
    sector: str | None = Query(default=None),
    direction: Literal["BULLISH", "NEUTRAL", "BEARISH"] | None = Query(default=None),
    liquid_only: bool = Query(default=True),
    limit: int = Query(default=50, ge=1, le=200),
    service: NepseDataService = Depends(get_data_service),
) -> SignalsResponse:
    """Return latest-date scored NEPSE scrip signals with conviction, whale flow & liquidity filters."""
    try:
        df = service.get_latest_live_signals().copy()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    available_sectors = sorted(df["Sector"].dropna().astype(str).unique().tolist())
    as_of_date = pd.Timestamp(df["Date"].max()).date().isoformat()

    if liquid_only:
        df = df.loc[df["Passes_Liquidity_Filter"].astype(bool)]
    if min_conviction > 0.0:
        df = df.loc[df["Conviction_Score"] >= min_conviction]
    if sector:
        df = df.loc[df["Sector"].str.upper() == sector.strip().upper()]
    if direction:
        df = df.loc[df["Predicted_Label"].str.upper() == direction.upper()]

    df = df.sort_values(
        by=["Conviction_Score", "Meta_Prob_Bull"],
        ascending=[False, False],
    ).head(limit)

    items = [row_to_signal_item(row) for _, row in df.iterrows()]
    return SignalsResponse(
        as_of_date=as_of_date,
        total_count=len(items),
        available_sectors=available_sectors,
        signals=items,
    )
