"""Pydantic v2 Request & Response Schemas for the NEPSE Quantitative FastAPI Backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ------------------------------------------------------------------------------
# 1. Market Regime, 2026 Policy & Sector Rotation Heatmap
# ------------------------------------------------------------------------------
class RegulatoryStatusModel(BaseModel):
    as_of_date: str
    trading_week: str
    stock_daily_limit_pct: float
    preopen_limit_pct: float
    index_circuit_breakers: list[str]
    individual_cgt_long_term_pct: float
    individual_cgt_short_term_pct: float
    institutional_cgt_pct: float
    sebon_fee_pct: float
    dp_fee_npr: float
    settlement_cycle: str = "T+2 (CDSC)"


class NRBMacroSnapshotModel(BaseModel):
    as_of_date: str
    interbank_rate: float
    cd_ratio: float
    base_rate: float
    wa_deposit_rate: float
    wa_lending_rate: float
    interest_spread: float
    cd_ratio_delta: float
    interbank_delta: float
    base_rate_delta: float


class SectorHeatmapItem(BaseModel):
    sector: str
    latest_level: float
    ret_1d_pct: float
    ret_5d_pct: float
    ret_20d_pct: float
    rs_vs_nepse_5d_pct: float
    rs_vs_nepse_20d_pct: float
    rotation_quadrant: Literal["LEADING", "IMPROVING", "WEAKENING", "LAGGING"]


class MarketRegimeResponse(BaseModel):
    as_of_date: str
    regime: Literal["BULL", "BEAR", "SIDEWAYS"]
    nepse_index: float
    nepse_change_1d_pct: float
    nepse_ret_5d_pct: float
    nepse_ret_20d_pct: float
    nepse_above_sma20: bool
    nepse_above_sma50: bool
    index_circuit_status: str
    regulatory_status: RegulatoryStatusModel
    nrb_macro: NRBMacroSnapshotModel
    sector_heatmap: list[SectorHeatmapItem]


# ------------------------------------------------------------------------------
# 2. High-Conviction Signals Screener
# ------------------------------------------------------------------------------
class ShapDriverModel(BaseModel):
    feature: str
    shap_value: float
    impact: Literal["POSITIVE", "NEGATIVE"]


class SignalItemModel(BaseModel):
    symbol: str
    sector: str
    as_of_date: str
    current_ltp: float
    diff_pct: float
    predicted_direction: Literal["BULLISH", "NEUTRAL", "BEARISH"]
    prob_bullish: float
    prob_neutral: float
    prob_bearish: float
    conviction_score: float
    model_agreement: float
    expected_ret_low_pct: float
    expected_ret_high_pct: float
    whale_net_accum_5d: float
    whale_net_accum_15d: float
    broker_conc_ratio_5d: float
    smart_money_status: str
    liquidity_score: float
    passes_liquidity_filter: bool
    is_circuit_locked: bool
    top_shap_drivers: list[ShapDriverModel]


class SignalsResponse(BaseModel):
    as_of_date: str
    total_count: int
    available_sectors: list[str]
    signals: list[SignalItemModel]


# ------------------------------------------------------------------------------
# 3. Interactive Scrip Deep-Dive
# ------------------------------------------------------------------------------
class OHLCVBarModel(BaseModel):
    time: str  # YYYY-MM-DD for TradingView lightweight-charts
    open: float
    high: float
    low: float
    close: float
    volume: float
    diff_pct: float
    is_circuit_locked: bool


class BrokerFlowPointModel(BaseModel):
    date: str
    whale_net_accum_5d: float
    whale_net_accum_15d: float
    broker_conc_ratio_5d: float
    smart_money_status: str


class SupportResistanceModel(BaseModel):
    predicted_resistance_5d: float
    predicted_support_5d: float
    technical_resistance_20d: float
    technical_support_20d: float
    pivot_level: float
    active_upper_circuit_price: float
    active_lower_circuit_price: float


class FundamentalsSnapshotModel(BaseModel):
    eps: float | None
    live_pe_ratio: float | None
    live_pb_ratio: float | None
    book_value: float | None
    paid_up_capital_cr: float | None
    npl_pct: float | None
    is_bfi: bool


class ScripDeepDiveResponse(BaseModel):
    symbol: str
    sector: str
    as_of_date: str
    signal: SignalItemModel
    support_resistance: SupportResistanceModel
    fundamentals: FundamentalsSnapshotModel
    shap_drivers: list[ShapDriverModel]
    ohlcv: list[OHLCVBarModel]
    broker_flow_history: list[BrokerFlowPointModel]


# ------------------------------------------------------------------------------
# 4. Interactive Backtest & Friction Simulator
# ------------------------------------------------------------------------------
class BacktestSimulateRequest(BaseModel):
    min_conviction: float = Field(default=70.0, ge=50.0, le=85.0)
    max_positions: int = Field(default=5, ge=1, le=10)
    initial_capital: float = Field(default=1_000_000.0, ge=100_000.0, le=500_000_000.0)
    min_prob_edge: float = Field(default=0.15, ge=0.0, le=0.50)
    stop_loss_pct: float = Field(default=-0.05, ge=-0.20, le=-0.01)
    slippage_bps: float = Field(default=10.0, ge=0.0, le=100.0)
    investor_type: Literal["INDIVIDUAL", "INSTITUTIONAL"] = "INDIVIDUAL"


class RiskMetricsModel(BaseModel):
    name: str
    total_return_pct: float
    cagr_pct: float
    annualized_vol_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    calmar_ratio: float


class FrictionBreakdownModel(BaseModel):
    total_brokerage_npr: float
    total_sebon_npr: float
    total_dp_npr: float
    total_cgt_npr: float
    total_slippage_npr: float
    total_friction_npr: float
    friction_drag_pct_of_initial: float


class EquityPointModel(BaseModel):
    date: str
    strategy_equity: float
    nepse_benchmark_equity: float
    ew_benchmark_equity: float
    drawdown_pct: float
    open_positions: int
    settled_cash: float
    pending_settlement_cash: float


class TradeLedgerItemModel(BaseModel):
    symbol: str
    sector: str
    entry_date: str
    exit_date: str
    holding_trading_days: int
    quantity: int
    entry_price: float
    exit_price: float
    wacc: float
    total_friction_npr: float
    cgt_paid_npr: float
    net_pnl_npr: float
    net_return_pct: float
    exit_reason: str


class BacktestSimulateResponse(BaseModel):
    start_date: str
    end_date: str
    trading_days: int
    initial_capital_npr: float
    final_equity_npr: float
    alpha_cagr_vs_nepse_pct: float
    alpha_cagr_vs_ew_pct: float
    strategy: RiskMetricsModel
    nepse_benchmark: RiskMetricsModel
    ew_benchmark: RiskMetricsModel
    total_trades: int
    win_rate_pct: float
    profit_factor: float
    avg_win_pct: float
    avg_loss_pct: float
    avg_holding_trading_days: float
    friction: FrictionBreakdownModel
    diagnostics: dict[str, int]
    equity_curve: list[EquityPointModel]
    recent_trades: list[TradeLedgerItemModel]


# ------------------------------------------------------------------------------
# 5. Live CSV Upload & Pipeline Trigger
# ------------------------------------------------------------------------------
class CsvUploadResponse(BaseModel):
    status: str
    dataset_type: str
    saved_path: str
    rows_uploaded: int
    pipeline_triggered: bool
    phase1_equity_rows: int | None = None
    phase2_feature_rows: int | None = None
    live_signals_scored: int | None = None
    latest_date: str | None = None
    message: str


# ------------------------------------------------------------------------------
# 6. Everyday Investor Advisor & Per-Stock Optimized Parameters
# ------------------------------------------------------------------------------
class MarketMoodModel(BaseModel):
    as_of_date: str
    mood: Literal["BULL", "SIDEWAYS", "BEAR"]
    mood_title: str
    mood_guidance: str
    nepse_index: float
    change_1d_pct: float
    change_20d_pct: float
    trading_week: str
    stock_daily_limit_pct: float
    cgt_short_term_pct: float
    cgt_long_term_pct: float
    settlement_note: str = "T+2 Settlement (shares & cash settle in 2 trading days)"


class StockReasonModel(BaseModel):
    text: str
    tone: Literal["POSITIVE", "NEGATIVE"]


class StockTunedParametersModel(BaseModel):
    min_conviction: float
    min_prob_edge_pct: float
    target_hold_days: int
    stop_loss_pct: float
    take_profit_pct: float
    recommended_max_allocation_pct: float
    median_daily_vol_pct: float
    annualized_vol_pct: float
    backtest_trades: int
    backtest_win_rate_pct: float
    backtest_avg_net_return_pct: float
    backtest_total_net_return_pct: float
    backtest_profit_factor: float
    backtest_max_drawdown_pct: float
    calibration_source: str
    analyst_note: str


class AdvisorStockCardModel(BaseModel):
    symbol: str
    sector: str
    sector_label: str
    as_of_date: str
    current_price: float
    change_1d_pct: float
    action: Literal["BUY", "WATCH", "AVOID"]
    confidence_label: str
    one_line_summary: str
    entry_low: float
    entry_high: float
    target_price: float
    target_gain_pct: float
    stop_loss_price: float
    stop_loss_pct: float
    target_hold_days: int
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    liquidity_label: str
    is_investable: bool
    recommended_max_allocation_pct: float
    backtest_trades: int
    backtest_win_rate_pct: float
    backtest_avg_net_return_pct: float
    tuned_params: StockTunedParametersModel
    reasons: list[StockReasonModel]


class AdvisorOverviewResponse(BaseModel):
    as_of_date: str
    data_source: str = "DEMO_MOCK"
    data_provider: str = "Synthetic NEPSE Demo"
    synced_at: str | None = None
    market_mood: MarketMoodModel
    buy_count: int
    watch_count: int
    avoid_count: int
    available_sectors: list[str]
    stocks: list[AdvisorStockCardModel]


class SimplePricePointModel(BaseModel):
    date: str
    close: float


class SimpleCompanyBasicsModel(BaseModel):
    eps: float | None = None
    pe_ratio: float | None = None
    book_value: float | None = None
    pb_ratio: float | None = None
    npl_pct: float | None = None
    is_bfi: bool = False
    valuation_note: str


class AdvisorStockDetailResponse(BaseModel):
    stock: AdvisorStockCardModel
    basics: SimpleCompanyBasicsModel
    price_history: list[SimplePricePointModel]
    active_upper_circuit: float
    active_lower_circuit: float


class InvestmentPlanRequest(BaseModel):
    symbol: str
    budget_npr: float = Field(default=100_000.0, gt=0.0, le=100_000_000.0)
    entry_price: float | None = Field(default=None, gt=0.0)
    target_price: float | None = Field(default=None, gt=0.0)
    stop_loss_price: float | None = Field(default=None, gt=0.0)


class InvestmentPlanResponse(BaseModel):
    symbol: str
    budget_npr: float
    entry_price: float
    target_price: float
    stop_loss_price: float
    shares: int
    actual_invested_npr: float
    unused_cash_npr: float
    buy_brokerage_npr: float
    buy_sebon_npr: float
    buy_dp_npr: float
    total_buy_fees_npr: float
    wacc_per_share: float
    expected_gross_sell_npr: float
    sell_fees_at_target_npr: float
    cgt_at_target_npr: float
    expected_net_profit_npr: float
    expected_net_return_pct: float
    max_loss_npr: float
    max_loss_pct: float
    small_ticket_warning: bool
    warning_message: str | None = None


class ReoptimizeResponse(BaseModel):
    status: str
    stocks_optimized: int
    message: str


class LiveSyncResponse(BaseModel):
    status: str
    nepse_index_latest: float
    latest_trading_date: str
    symbols_fetched: int
    equity_ohlcv_rows: int
    message: str
