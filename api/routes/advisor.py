"""Plain-English NEPSE Everyday Investor Advisor & Calculator Routes."""

from __future__ import annotations

import json
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Query
import pandas as pd

from api.dependencies import NepseDataService, get_data_service
from api.models import (
    AdvisorOverviewResponse,
    AdvisorStockCardModel,
    AdvisorStockDetailResponse,
    InvestmentPlanRequest,
    InvestmentPlanResponse,
    LiveSyncResponse,
    MarketMoodModel,
    ReoptimizeResponse,
    SimpleCompanyBasicsModel,
    SimplePricePointModel,
    StockReasonModel,
    StockTunedParametersModel,
)
from backtest.stock_optimizer import (
    StockOptimalProfile,
    calculate_investment_plan,
    evaluate_investor_action,
    friendly_sector_name,
    translate_shap_driver,
)
from config.nepse_constants import NepseSector
from config.nepse_rules import (
    TRADING_WEEK_REFORM_DATE,
    get_regime_snapshot,
    get_stock_circuit_limit,
)
from data_pipeline.database import ParquetStore
from data_pipeline.live_fetcher import NepseLiveDataFetcher
from data_pipeline.pipeline import Phase1Pipeline
from features.pipeline import FeaturePipeline

router = APIRouter(prefix="/api/advisor", tags=["Everyday Investor Advisor"])


def _build_plain_reasons(row: pd.Series, profile: StockOptimalProfile) -> list[StockReasonModel]:
    """Build 3–4 plain-English reasons explaining the stock's current rating."""
    reasons: list[StockReasonModel] = []
    seen_texts: set[str] = set()

    if not bool(row.get("Passes_Liquidity_Filter", False)) or not profile.is_investable:
        reasons.append(
            StockReasonModel(
                text="Low daily trading volume — it can be hard to sell quickly at a fair price",
                tone="NEGATIVE",
            )
        )
        seen_texts.add(reasons[-1].text)

    raw_shap = row.get("Top_SHAP_Drivers_JSON", "[]")
    try:
        parsed_shap = json.loads(str(raw_shap)) if pd.notna(raw_shap) else []
    except json.JSONDecodeError:
        parsed_shap = []

    for driver in parsed_shap:
        feat = str(driver.get("feature", ""))
        impact = "POSITIVE" if str(driver.get("impact", "POSITIVE")) == "POSITIVE" else "NEGATIVE"
        text = translate_shap_driver(feat, impact)
        if text not in seen_texts:
            seen_texts.add(text)
            reasons.append(StockReasonModel(text=text, tone=impact))
        if len(reasons) >= 4:
            break

    if not reasons:
        reasons.append(
            StockReasonModel(
                text="Price movement is currently mixed with no strong breakout yet",
                tone="POSITIVE",
            )
        )

    return reasons


def _build_stock_card(
    row: pd.Series,
    profile: StockOptimalProfile,
) -> AdvisorStockCardModel:
    """Assemble an everyday-investor stock card using its historically tuned profile."""
    ltp = round(float(row["Close"]), 2)
    diff_pct = round(float(row.get("Adj_Diff_Pct", row.get("Diff_Pct", 0.0))), 2)
    as_of = pd.Timestamp(row["Date"]).date().isoformat()

    action, confidence_label, summary = evaluate_investor_action(row, profile)

    # Realistic entry band around LTP (±1% for calm stocks, ±1.5% for active stocks)
    band = 0.01 if profile.risk_level == "LOW" else 0.015
    entry_low = round(ltp * (1.0 - band), 2)
    entry_high = round(ltp * (1.0 + band * 0.5), 2)
    target_price = round(ltp * (1.0 + profile.take_profit_pct), 2)
    stop_price = round(ltp * (1.0 + profile.stop_loss_pct), 2)

    passes_liq = bool(row.get("Passes_Liquidity_Filter", False)) and profile.is_investable
    liquidity_label = "Easy to Buy & Sell" if passes_liq else "Low Volume — Caution"

    tuned_model = StockTunedParametersModel(
        min_conviction=round(profile.min_conviction, 1),
        min_prob_edge_pct=round(profile.min_prob_edge * 100.0, 1),
        target_hold_days=profile.target_hold_days,
        stop_loss_pct=round(abs(profile.stop_loss_pct) * 100.0, 1),
        take_profit_pct=round(profile.take_profit_pct * 100.0, 1),
        recommended_max_allocation_pct=profile.recommended_max_allocation_pct,
        median_daily_vol_pct=profile.median_daily_vol_pct,
        annualized_vol_pct=profile.annualized_vol_pct,
        backtest_trades=profile.backtest_trades,
        backtest_win_rate_pct=profile.backtest_win_rate_pct,
        backtest_avg_net_return_pct=profile.backtest_avg_net_return_pct,
        backtest_total_net_return_pct=profile.backtest_total_net_return_pct,
        backtest_profit_factor=profile.backtest_profit_factor,
        backtest_max_drawdown_pct=profile.backtest_max_drawdown_pct,
        calibration_source=profile.calibration_source,
        analyst_note=profile.analyst_note,
    )

    return AdvisorStockCardModel(
        symbol=profile.symbol,
        sector=profile.sector,
        sector_label=profile.sector_label,
        as_of_date=as_of,
        current_price=ltp,
        change_1d_pct=diff_pct,
        action=action,  # type: ignore[arg-type]
        confidence_label=confidence_label,
        one_line_summary=summary,
        entry_low=entry_low,
        entry_high=entry_high,
        target_price=target_price,
        target_gain_pct=round(profile.take_profit_pct * 100.0, 1),
        stop_loss_price=stop_price,
        stop_loss_pct=round(abs(profile.stop_loss_pct) * 100.0, 1),
        target_hold_days=profile.target_hold_days,
        risk_level=profile.risk_level,  # type: ignore[arg-type]
        liquidity_label=liquidity_label,
        is_investable=passes_liq,
        recommended_max_allocation_pct=profile.recommended_max_allocation_pct,
        backtest_trades=profile.backtest_trades,
        backtest_win_rate_pct=profile.backtest_win_rate_pct,
        backtest_avg_net_return_pct=profile.backtest_avg_net_return_pct,
        tuned_params=tuned_model,
        reasons=_build_plain_reasons(row, profile),
    )


def _build_market_mood(service: NepseDataService) -> MarketMoodModel:
    """Create a plain-English summary of overall NEPSE market conditions."""
    idx_df = service.read_parquet(ParquetStore.SECTOR_INDICES).copy()
    idx_df["Date"] = pd.to_datetime(idx_df["Date"]).dt.normalize()
    idx_df["Symbol"] = idx_df["Symbol"].astype(str).str.upper()

    nepse_df = idx_df.loc[idx_df["Symbol"] == NepseSector.NEPSE_INDEX.value].sort_values("Date")
    if nepse_df.empty:
        raise HTTPException(status_code=404, detail="NEPSE composite index data unavailable")

    closes = nepse_df["Close"].astype(float)
    latest = nepse_df.iloc[-1]
    as_of_dt = pd.Timestamp(latest["Date"]).date()
    level = float(latest["Close"])
    change_1d = float(latest["Diff_Pct"])
    ret_20d = float((closes.iloc[-1] / closes.iloc[-21] - 1.0) * 100.0) if len(closes) >= 21 else 0.0
    sma20 = float(closes.tail(20).mean())
    above_sma20 = level >= sma20

    if ret_20d >= 3.0 and above_sma20:
        mood = "BULL"
        title = "Market is Rising (Favorable)"
        guidance = (
            "The broader NEPSE trend is positive. Good time to focus on Buy setups, "
            "while still using each stock's stop-loss to protect profits."
        )
    elif ret_20d <= -3.0 and not above_sma20:
        mood = "BEAR"
        title = "Market is Weak (Be Careful)"
        guidance = (
            "The overall NEPSE market is sliding. Keep extra cash safe, stick only to "
            "smaller position sizes, and avoid chasing risky stocks."
        )
    else:
        mood = "SIDEWAYS"
        title = "Market is Steady / Sideways"
        guidance = (
            "NEPSE is moving in a range without a strong market-wide rally. Be selective — "
            "focus only on stocks marked 'Buy' with solid past win rates."
        )

    snap = get_regime_snapshot(as_of_dt)
    trading_week = "Mon–Fri" if as_of_dt >= TRADING_WEEK_REFORM_DATE else "Sun–Thu"

    return MarketMoodModel(
        as_of_date=as_of_dt.isoformat(),
        mood=mood,  # type: ignore[arg-type]
        mood_title=title,
        mood_guidance=guidance,
        nepse_index=round(level, 2),
        change_1d_pct=round(change_1d, 2),
        change_20d_pct=round(ret_20d, 2),
        trading_week=trading_week,
        stock_daily_limit_pct=round(snap.stock_daily_limit * 100.0, 1),
        cgt_short_term_pct=round(snap.cgt_rule.individual_short_term_rate * 100.0, 2),
        cgt_long_term_pct=round(snap.cgt_rule.individual_long_term_rate * 100.0, 2),
    )


@router.get("/overview", response_model=AdvisorOverviewResponse)
def get_advisor_overview(
    service: NepseDataService = Depends(get_data_service),
) -> AdvisorOverviewResponse:
    """Return plain-English NEPSE market mood and all stocks with tuned parameters."""
    try:
        mood = _build_market_mood(service)
        live_df = service.get_latest_live_signals()
        profiles = service.get_stock_optimal_profiles()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    cards: list[AdvisorStockCardModel] = []
    for _, row in live_df.iterrows():
        sym = str(row["Symbol"]).upper()
        prof = profiles.get(sym)
        if prof is None:
            continue
        cards.append(_build_stock_card(row, prof))

    action_rank = {"BUY": 0, "WATCH": 1, "AVOID": 2}
    cards.sort(
        key=lambda c: (
            action_rank[c.action],
            -c.backtest_win_rate_pct if c.action == "BUY" else 0.0,
            -c.backtest_avg_net_return_pct,
            c.symbol,
        )
    )

    buy_count = sum(1 for c in cards if c.action == "BUY")
    watch_count = sum(1 for c in cards if c.action == "WATCH")
    avoid_count = sum(1 for c in cards if c.action == "AVOID")
    sectors = sorted({c.sector_label for c in cards})
    meta = NepseLiveDataFetcher.read_source_meta(service.settings.raw_data_dir)

    return AdvisorOverviewResponse(
        as_of_date=mood.as_of_date,
        data_source=str(meta.get("source", "DEMO_MOCK")),
        data_provider=str(meta.get("provider", "Synthetic NEPSE Demo")),
        synced_at=meta.get("synced_at"),
        market_mood=mood,
        buy_count=buy_count,
        watch_count=watch_count,
        avoid_count=avoid_count,
        available_sectors=sectors,
        stocks=cards,
    )


@router.get("/stock/{symbol}", response_model=AdvisorStockDetailResponse)
def get_advisor_stock_detail(
    symbol: str,
    lookback_days: int = Query(default=90, ge=20, le=365),
    service: NepseDataService = Depends(get_data_service),
) -> AdvisorStockDetailResponse:
    """Return simple everyday-investor details, price chart, basics & tuned settings."""
    sym_upper = symbol.strip().upper()
    try:
        features_df = service.read_parquet(ParquetStore.FEATURES_MATRIX)
        live_df = service.get_latest_live_signals()
        profiles = service.get_stock_optimal_profiles()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    matches = live_df.loc[live_df["Symbol"] == sym_upper]
    if matches.empty or sym_upper not in profiles:
        raise HTTPException(status_code=404, detail=f"Stock {sym_upper!r} not found")

    sig_row = matches.iloc[0]
    profile = profiles[sym_upper]
    card = _build_stock_card(sig_row, profile)

    sym_hist = (
        features_df.loc[features_df["Symbol"] == sym_upper]
        .sort_values("Date")
        .tail(lookback_days)
        .reset_index(drop=True)
    )
    if sym_hist.empty:
        raise HTTPException(status_code=404, detail=f"No price history for {sym_upper!r}")

    latest_bar = sym_hist.iloc[-1]
    latest_dt = pd.Timestamp(latest_bar["Date"]).date()
    limit = get_stock_circuit_limit(latest_dt)
    ltp = card.current_price

    def _opt(val: object) -> float | None:
        return round(float(val), 2) if pd.notna(val) else None

    is_bfi = bool(float(latest_bar.get("Is_BFI", 0.0)) > 0.5)
    eps = _opt(latest_bar.get("Fund_EPS"))
    pe = _opt(latest_bar.get("Live_PE_Ratio"))
    bv = _opt(latest_bar.get("Fund_Book_Value"))
    pb = _opt(latest_bar.get("Live_PB_Ratio"))
    npl = _opt(latest_bar.get("Fund_NPL_Pct")) if is_bfi else None

    if pe is not None and pe > 0:
        if pe < 18:
            val_note = f"Reasonably priced (P/E of {pe:.1f}x is moderate relative to earnings)."
        elif pe < 30:
            val_note = f"Fairly valued (P/E of {pe:.1f}x reflects steady growth expectations)."
        else:
            val_note = f"Growth-priced (P/E of {pe:.1f}x is on the higher side — stick to your stop-loss)."
    else:
        val_note = f"Active {friendly_sector_name(profile.sector)} stock on NEPSE."

    basics = SimpleCompanyBasicsModel(
        eps=eps,
        pe_ratio=pe,
        book_value=bv,
        pb_ratio=pb,
        npl_pct=npl,
        is_bfi=is_bfi,
        valuation_note=val_note,
    )

    price_history = [
        SimplePricePointModel(
            date=pd.Timestamp(r.Date).date().isoformat(),
            close=round(float(r.Adj_Close), 2),
        )
        for r in sym_hist.itertuples(index=False)
    ]

    return AdvisorStockDetailResponse(
        stock=card,
        basics=basics,
        price_history=price_history,
        active_upper_circuit=round(ltp * (1.0 + limit), 2),
        active_lower_circuit=round(ltp * (1.0 - limit), 2),
    )


@router.post("/calculate", response_model=InvestmentPlanResponse)
def calculate_plan(
    payload: InvestmentPlanRequest,
    service: NepseDataService = Depends(get_data_service),
) -> InvestmentPlanResponse:
    """Compute exact NEPSE shares, broker/SEBON/DP/CGT fees, and expected profit/risk."""
    sym_upper = payload.symbol.strip().upper()
    try:
        live_df = service.get_latest_live_signals()
        profiles = service.get_stock_optimal_profiles()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    matches = live_df.loc[live_df["Symbol"] == sym_upper]
    if matches.empty or sym_upper not in profiles:
        raise HTTPException(status_code=404, detail=f"Stock {sym_upper!r} not found")

    row = matches.iloc[0]
    prof = profiles[sym_upper]
    as_of_dt = pd.Timestamp(row["Date"]).date()

    entry = payload.entry_price or round(float(row["Close"]), 2)
    target = payload.target_price or round(entry * (1.0 + prof.take_profit_pct), 2)
    stop = payload.stop_loss_price or round(entry * (1.0 + prof.stop_loss_pct), 2)

    calc = calculate_investment_plan(
        symbol=sym_upper,
        budget_npr=payload.budget_npr,
        entry_price=entry,
        target_price=target,
        stop_loss_price=stop,
        hold_trading_days=prof.target_hold_days,
        as_of_date=as_of_dt,
    )
    return InvestmentPlanResponse(**asdict(calc))


@router.post("/reoptimize", response_model=ReoptimizeResponse)
def reoptimize_stock_parameters(
    service: NepseDataService = Depends(get_data_service),
) -> ReoptimizeResponse:
    """Re-run the historical per-stock parameter optimizer and refresh cache."""
    try:
        profiles = service.get_stock_optimal_profiles(force_recompute=True)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return ReoptimizeResponse(
        status="SUCCESS",
        stocks_optimized=len(profiles),
        message=f"Re-tuned optimal NEPSE investing parameters for {len(profiles)} stocks from historical data.",
    )


@router.post("/sync-live", response_model=LiveSyncResponse)
def sync_live_nepse(
    service: NepseDataService = Depends(get_data_service),
) -> LiveSyncResponse:
    """Fetch latest official NEPSE prices & indices and refresh live recommendations."""
    try:
        sync_summary = NepseLiveDataFetcher(settings=service.settings).sync_all(
            include_floorsheet=True
        )
        Phase1Pipeline(settings=service.settings).run()
        FeaturePipeline(settings=service.settings).run()
        service.invalidate_cache()
        service.get_latest_live_signals()
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Live NEPSE sync failed: {exc}",
        ) from exc

    return LiveSyncResponse(
        status="SUCCESS",
        nepse_index_latest=sync_summary.nepse_index_latest,
        latest_trading_date=sync_summary.latest_trading_date,
        symbols_fetched=sync_summary.symbols_fetched,
        equity_ohlcv_rows=sync_summary.equity_ohlcv_rows,
        message=(
            f"Synced live NEPSE data through {sync_summary.latest_trading_date} "
            f"(NEPSE Index: {sync_summary.nepse_index_latest:,.2f}, "
            f"{sync_summary.symbols_fetched} stocks updated)."
        ),
    )
