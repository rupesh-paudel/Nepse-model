"""Market Regime, 2026 Regulatory Policy & Sector Rotation Heatmap Routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
import pandas as pd

from api.dependencies import NepseDataService, get_data_service
from api.models import (
    MarketRegimeResponse,
    NRBMacroSnapshotModel,
    RegulatoryStatusModel,
    SectorHeatmapItem,
)
from config.nepse_constants import NepseSector
from config.nepse_rules import TRADING_WEEK_REFORM_DATE, get_regime_snapshot
from data_pipeline.database import ParquetStore

router = APIRouter(prefix="/api/market", tags=["Market Regime"])


@router.get("/regime", response_model=MarketRegimeResponse)
def get_market_regime(
    service: NepseDataService = Depends(get_data_service),
) -> MarketRegimeResponse:
    """Return latest NEPSE market regime, active 2026 rules, NRB macro, and Sector Heatmap."""
    try:
        idx_df = service.read_parquet(ParquetStore.SECTOR_INDICES).copy()
        macro_df = service.read_parquet(ParquetStore.NRB_MACRO).copy()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    idx_df["Date"] = pd.to_datetime(idx_df["Date"]).dt.normalize()
    idx_df["Symbol"] = idx_df["Symbol"].astype(str).str.upper()

    nepse_df = idx_df.loc[idx_df["Symbol"] == NepseSector.NEPSE_INDEX.value].sort_values("Date")
    if nepse_df.empty:
        raise HTTPException(status_code=404, detail="NEPSE composite index data unavailable")

    closes = nepse_df["Close"].astype(float)
    latest_row = nepse_df.iloc[-1]
    as_of_dt = pd.Timestamp(latest_row["Date"]).date()
    latest_level = float(latest_row["Close"])
    change_1d = float(latest_row["Diff_Pct"])

    ret_5d = float((closes.iloc[-1] / closes.iloc[-6] - 1.0) * 100.0) if len(closes) >= 6 else 0.0
    ret_20d = float((closes.iloc[-1] / closes.iloc[-21] - 1.0) * 100.0) if len(closes) >= 21 else 0.0
    sma20 = float(closes.tail(20).mean())
    sma50 = float(closes.tail(50).mean())
    above_sma20 = latest_level >= sma20
    above_sma50 = latest_level >= sma50

    if ret_20d >= 3.0 and above_sma20:
        regime = "BULL"
    elif ret_20d <= -3.0 and not above_sma20:
        regime = "BEAR"
    else:
        regime = "SIDEWAYS"

    # Active 2026 regulatory snapshot
    snap = get_regime_snapshot(as_of_dt)
    trading_week_str = (
        "Mon–Fri (2026 Reform)" if as_of_dt >= TRADING_WEEK_REFORM_DATE else "Sun–Thu (Legacy)"
    )
    circuit_labels = [
        f"{int(t.threshold_pct * 100)}% ({t.halt_minutes}m halt)"
        if t.halt_minutes is not None
        else f"{int(t.threshold_pct * 100)}% (Day halt)"
        for t in snap.index_circuit_breakers
    ]
    reg_status = RegulatoryStatusModel(
        as_of_date=as_of_dt.isoformat(),
        trading_week=trading_week_str,
        stock_daily_limit_pct=round(snap.stock_daily_limit * 100.0, 1),
        preopen_limit_pct=round(snap.stock_preopen_limit * 100.0, 1),
        index_circuit_breakers=circuit_labels,
        individual_cgt_long_term_pct=round(snap.cgt_rule.individual_long_term_rate * 100.0, 2),
        individual_cgt_short_term_pct=round(snap.cgt_rule.individual_short_term_rate * 100.0, 2),
        institutional_cgt_pct=round(snap.cgt_rule.institutional_rate * 100.0, 2),
        sebon_fee_pct=round(snap.cgt_rule.sebon_fee_rate * 100.0, 4),
        dp_fee_npr=snap.cgt_rule.dp_fee_npr,
    )

    # Latest NRB macro snapshot
    macro_df["Date"] = pd.to_datetime(macro_df["Date"]).dt.normalize()
    macro_df = macro_df.sort_values("Date").reset_index(drop=True)
    m_cur = macro_df.iloc[-1]
    m_prev = macro_df.iloc[-2] if len(macro_df) >= 2 else m_cur
    nrb_snap = NRBMacroSnapshotModel(
        as_of_date=pd.Timestamp(m_cur["Date"]).date().isoformat(),
        interbank_rate=round(float(m_cur["Interbank_Rate"]), 2),
        cd_ratio=round(float(m_cur["CD_Ratio"]), 2),
        base_rate=round(float(m_cur["Base_Rate"]), 2),
        wa_deposit_rate=round(float(m_cur["WA_Deposit_Rate"]), 2),
        wa_lending_rate=round(float(m_cur["WA_Lending_Rate"]), 2),
        interest_spread=round(float(m_cur["WA_Lending_Rate"] - m_cur["WA_Deposit_Rate"]), 2),
        cd_ratio_delta=round(float(m_cur["CD_Ratio"] - m_prev["CD_Ratio"]), 2),
        interbank_delta=round(float(m_cur["Interbank_Rate"] - m_prev["Interbank_Rate"]), 2),
        base_rate_delta=round(float(m_cur["Base_Rate"] - m_prev["Base_Rate"]), 2),
    )

    # Sector Rotation Heatmap across all sub-indices
    heatmap: list[SectorHeatmapItem] = []
    sub_indices = idx_df.loc[idx_df["Symbol"] != NepseSector.NEPSE_INDEX.value]
    for sec, grp in sub_indices.groupby("Symbol", sort=True):
        g = grp.sort_values("Date")
        s_closes = g["Close"].astype(float)
        s_latest = g.iloc[-1]
        s_ret_1d = float(s_latest["Diff_Pct"])
        s_ret_5d = float((s_closes.iloc[-1] / s_closes.iloc[-6] - 1.0) * 100.0) if len(s_closes) >= 6 else 0.0
        s_ret_20d = float((s_closes.iloc[-1] / s_closes.iloc[-21] - 1.0) * 100.0) if len(s_closes) >= 21 else 0.0
        rs_5d = s_ret_5d - ret_5d
        rs_20d = s_ret_20d - ret_20d

        if rs_20d >= 0.0 and rs_5d >= 0.0:
            quadrant = "LEADING"
        elif rs_20d < 0.0 and rs_5d >= 0.0:
            quadrant = "IMPROVING"
        elif rs_20d >= 0.0 and rs_5d < 0.0:
            quadrant = "WEAKENING"
        else:
            quadrant = "LAGGING"

        heatmap.append(
            SectorHeatmapItem(
                sector=str(sec),
                latest_level=round(float(s_latest["Close"]), 2),
                ret_1d_pct=round(s_ret_1d, 2),
                ret_5d_pct=round(s_ret_5d, 2),
                ret_20d_pct=round(s_ret_20d, 2),
                rs_vs_nepse_5d_pct=round(rs_5d, 2),
                rs_vs_nepse_20d_pct=round(rs_20d, 2),
                rotation_quadrant=quadrant,
            )
        )

    heatmap.sort(key=lambda item: item.rs_vs_nepse_20d_pct, reverse=True)

    return MarketRegimeResponse(
        as_of_date=as_of_dt.isoformat(),
        regime=regime,
        nepse_index=round(latest_level, 2),
        nepse_change_1d_pct=round(change_1d, 2),
        nepse_ret_5d_pct=round(ret_5d, 2),
        nepse_ret_20d_pct=round(ret_20d, 2),
        nepse_above_sma20=above_sma20,
        nepse_above_sma50=above_sma50,
        index_circuit_status=str(latest_row.get("Index_Circuit_Status", "NONE")),
        regulatory_status=reg_status,
        nrb_macro=nrb_snap,
        sector_heatmap=heatmap,
    )
