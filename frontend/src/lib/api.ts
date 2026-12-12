export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";

export interface RegulatoryStatus {
  as_of_date: string;
  trading_week: string;
  stock_daily_limit_pct: number;
  preopen_limit_pct: number;
  index_circuit_breakers: string[];
  individual_cgt_long_term_pct: number;
  individual_cgt_short_term_pct: number;
  institutional_cgt_pct: number;
  sebon_fee_pct: number;
  dp_fee_npr: number;
  settlement_cycle: string;
}

export interface NRBMacroSnapshot {
  as_of_date: string;
  interbank_rate: number;
  cd_ratio: number;
  base_rate: number;
  wa_deposit_rate: number;
  wa_lending_rate: number;
  interest_spread: number;
  cd_ratio_delta: number;
  interbank_delta: number;
  base_rate_delta: number;
}

export interface SectorHeatmapItem {
  sector: string;
  latest_level: number;
  ret_1d_pct: number;
  ret_5d_pct: number;
  ret_20d_pct: number;
  rs_vs_nepse_5d_pct: number;
  rs_vs_nepse_20d_pct: number;
  rotation_quadrant: "LEADING" | "IMPROVING" | "WEAKENING" | "LAGGING";
}

export interface MarketRegimeResponse {
  as_of_date: string;
  regime: "BULL" | "BEAR" | "SIDEWAYS";
  nepse_index: number;
  nepse_change_1d_pct: number;
  nepse_ret_5d_pct: number;
  nepse_ret_20d_pct: number;
  nepse_above_sma20: boolean;
  nepse_above_sma50: boolean;
  index_circuit_status: string;
  regulatory_status: RegulatoryStatus;
  nrb_macro: NRBMacroSnapshot;
  sector_heatmap: SectorHeatmapItem[];
}

export interface ShapDriver {
  feature: string;
  shap_value: number;
  impact: "POSITIVE" | "NEGATIVE";
}

export interface SignalItem {
  symbol: string;
  sector: string;
  as_of_date: string;
  current_ltp: number;
  diff_pct: number;
  predicted_direction: "BULLISH" | "NEUTRAL" | "BEARISH";
  prob_bullish: number;
  prob_neutral: number;
  prob_bearish: number;
  conviction_score: number;
  model_agreement: number;
  expected_ret_low_pct: number;
  expected_ret_high_pct: number;
  whale_net_accum_5d: number;
  whale_net_accum_15d: number;
  broker_conc_ratio_5d: number;
  smart_money_status: string;
  liquidity_score: number;
  passes_liquidity_filter: boolean;
  is_circuit_locked: boolean;
  top_shap_drivers: ShapDriver[];
}

export interface SignalsResponse {
  as_of_date: string;
  total_count: number;
  available_sectors: string[];
  signals: SignalItem[];
}

export interface OHLCVBar {
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  diff_pct: number;
  is_circuit_locked: boolean;
}

export interface BrokerFlowPoint {
  date: string;
  whale_net_accum_5d: number;
  whale_net_accum_15d: number;
  broker_conc_ratio_5d: number;
  smart_money_status: string;
}

export interface SupportResistance {
  predicted_resistance_5d: number;
  predicted_support_5d: number;
  technical_resistance_20d: number;
  technical_support_20d: number;
  pivot_level: number;
  active_upper_circuit_price: number;
  active_lower_circuit_price: number;
}

export interface FundamentalsSnapshot {
  eps: number | null;
  live_pe_ratio: number | null;
  live_pb_ratio: number | null;
  book_value: number | null;
  paid_up_capital_cr: number | null;
  npl_pct: number | null;
  is_bfi: boolean;
}

export interface ScripDeepDiveResponse {
  symbol: string;
  sector: string;
  as_of_date: string;
  signal: SignalItem;
  support_resistance: SupportResistance;
  fundamentals: FundamentalsSnapshot;
  shap_drivers: ShapDriver[];
  ohlcv: OHLCVBar[];
  broker_flow_history: BrokerFlowPoint[];
}

export interface BacktestSimulateRequest {
  min_conviction: number;
  max_positions: number;
  initial_capital: number;
  min_prob_edge?: number;
  stop_loss_pct?: number;
  slippage_bps?: number;
  investor_type?: "INDIVIDUAL" | "INSTITUTIONAL";
}

export interface RiskMetrics {
  name: string;
  total_return_pct: number;
  cagr_pct: number;
  annualized_vol_pct: number;
  sharpe_ratio: number;
  sortino_ratio: number;
  max_drawdown_pct: number;
  calmar_ratio: number;
}

export interface FrictionBreakdown {
  total_brokerage_npr: number;
  total_sebon_npr: number;
  total_dp_npr: number;
  total_cgt_npr: number;
  total_slippage_npr: number;
  total_friction_npr: number;
  friction_drag_pct_of_initial: number;
}

export interface EquityPoint {
  date: string;
  strategy_equity: number;
  nepse_benchmark_equity: number;
  ew_benchmark_equity: number;
  drawdown_pct: number;
  open_positions: number;
  settled_cash: number;
  pending_settlement_cash: number;
}

export interface TradeLedgerItem {
  symbol: string;
  sector: string;
  entry_date: string;
  exit_date: string;
  holding_trading_days: number;
  quantity: number;
  entry_price: number;
  exit_price: number;
  wacc: number;
  total_friction_npr: number;
  cgt_paid_npr: number;
  net_pnl_npr: number;
  net_return_pct: number;
  exit_reason: string;
}

export interface BacktestSimulateResponse {
  start_date: string;
  end_date: string;
  trading_days: number;
  initial_capital_npr: number;
  final_equity_npr: number;
  alpha_cagr_vs_nepse_pct: number;
  alpha_cagr_vs_ew_pct: number;
  strategy: RiskMetrics;
  nepse_benchmark: RiskMetrics;
  ew_benchmark: RiskMetrics;
  total_trades: number;
  win_rate_pct: number;
  profit_factor: number;
  avg_win_pct: number;
  avg_loss_pct: number;
  avg_holding_trading_days: number;
  friction: FrictionBreakdown;
  diagnostics: Record<string, number>;
  equity_curve: EquityPoint[];
  recent_trades: TradeLedgerItem[];
}

export interface CsvUploadResponse {
  status: string;
  dataset_type: string;
  saved_path: string;
  rows_uploaded: number;
  pipeline_triggered: boolean;
  phase1_equity_rows: number | null;
  phase2_feature_rows: number | null;
  live_signals_scored: number | null;
  latest_date: string | null;
  message: string;
}

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`API ${res.status}: ${body}`);
  }
  return (await res.json()) as T;
}

export async function fetchMarketRegime(): Promise<MarketRegimeResponse> {
  const res = await fetch(`${API_BASE_URL}/api/market/regime`, { cache: "no-store" });
  return handleJson<MarketRegimeResponse>(res);
}

export async function fetchSignals(params: {
  min_conviction?: number;
  sector?: string;
  direction?: string;
  liquid_only?: boolean;
}): Promise<SignalsResponse> {
  const qs = new URLSearchParams();
  if (params.min_conviction !== undefined) {
    qs.set("min_conviction", String(params.min_conviction));
  }
  if (params.sector && params.sector !== "ALL") {
    qs.set("sector", params.sector);
  }
  if (params.direction && params.direction !== "ALL") {
    qs.set("direction", params.direction);
  }
  if (params.liquid_only !== undefined) {
    qs.set("liquid_only", String(params.liquid_only));
  }
  const res = await fetch(`${API_BASE_URL}/api/signals?${qs.toString()}`, {
    cache: "no-store",
  });
  return handleJson<SignalsResponse>(res);
}

export async function fetchScripDeepDive(
  symbol: string,
  lookbackDays = 180
): Promise<ScripDeepDiveResponse> {
  const res = await fetch(
    `${API_BASE_URL}/api/scrip/${encodeURIComponent(symbol)}?lookback_days=${lookbackDays}`,
    { cache: "no-store" }
  );
  return handleJson<ScripDeepDiveResponse>(res);
}

export async function simulateBacktest(
  payload: BacktestSimulateRequest
): Promise<BacktestSimulateResponse> {
  const res = await fetch(`${API_BASE_URL}/api/backtest/simulate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleJson<BacktestSimulateResponse>(res);
}

export async function uploadNepseCsv(
  file: File,
  datasetType: "ohlcv" | "floorsheet" | "corporate_actions" | "fundamentals" | "nrb_macro",
  triggerPipeline = true
): Promise<CsvUploadResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("dataset_type", datasetType);
  form.append("trigger_pipeline", String(triggerPipeline));

  const res = await fetch(`${API_BASE_URL}/api/ingest/upload-csv`, {
    method: "POST",
    body: form,
  });
  return handleJson<CsvUploadResponse>(res);
}

export function formatNPR(value: number): string {
  const sign = value < 0 ? "-" : "";
  const absVal = Math.abs(value);
  return `${sign}Rs. ${absVal.toLocaleString("en-IN", {
    minimumFractionDigits: 0,
    maximumFractionDigits: 0,
  })}`;
}

export function formatNPRDecimal(value: number): string {
  const sign = value < 0 ? "-" : "";
  const absVal = Math.abs(value);
  return `${sign}Rs. ${absVal.toLocaleString("en-IN", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

// ------------------------------------------------------------------------------
// Everyday Investor Advisor Types & API Clients
// ------------------------------------------------------------------------------

export interface MarketMood {
  as_of_date: string;
  mood: "BULL" | "SIDEWAYS" | "BEAR";
  mood_title: string;
  mood_guidance: string;
  nepse_index: number;
  change_1d_pct: number;
  change_20d_pct: number;
  trading_week: string;
  stock_daily_limit_pct: number;
  cgt_short_term_pct: number;
  cgt_long_term_pct: number;
  settlement_note: string;
}

export interface StockReason {
  text: string;
  tone: "POSITIVE" | "NEGATIVE";
}

export interface StockTunedParameters {
  min_conviction: number;
  min_prob_edge_pct: number;
  target_hold_days: number;
  stop_loss_pct: number;
  take_profit_pct: number;
  recommended_max_allocation_pct: number;
  median_daily_vol_pct: number;
  annualized_vol_pct: number;
  backtest_trades: number;
  backtest_win_rate_pct: number;
  backtest_avg_net_return_pct: number;
  backtest_total_net_return_pct: number;
  backtest_profit_factor: number;
  backtest_max_drawdown_pct: number;
  calibration_source: string;
  analyst_note: string;
}

export interface AdvisorStockCard {
  symbol: string;
  sector: string;
  sector_label: string;
  as_of_date: string;
  current_price: number;
  change_1d_pct: number;
  action: "BUY" | "WATCH" | "AVOID";
  confidence_label: string;
  one_line_summary: string;
  entry_low: number;
  entry_high: number;
  target_price: number;
  target_gain_pct: number;
  stop_loss_price: number;
  stop_loss_pct: number;
  target_hold_days: number;
  risk_level: "LOW" | "MEDIUM" | "HIGH";
  liquidity_label: string;
  is_investable: boolean;
  recommended_max_allocation_pct: number;
  backtest_trades: number;
  backtest_win_rate_pct: number;
  backtest_avg_net_return_pct: number;
  tuned_params: StockTunedParameters;
  reasons: StockReason[];
}

export interface AdvisorOverviewResponse {
  as_of_date: string;
  data_source: string;
  data_provider: string;
  synced_at: string | null;
  market_mood: MarketMood;
  buy_count: number;
  watch_count: number;
  avoid_count: number;
  available_sectors: string[];
  stocks: AdvisorStockCard[];
}

export interface LiveSyncResponse {
  status: string;
  nepse_index_latest: number;
  latest_trading_date: string;
  symbols_fetched: number;
  equity_ohlcv_rows: number;
  message: string;
}

export interface SimplePricePoint {
  date: string;
  close: number;
}

export interface SimpleCompanyBasics {
  eps: number | null;
  pe_ratio: number | null;
  book_value: number | null;
  pb_ratio: number | null;
  npl_pct: number | null;
  is_bfi: boolean;
  valuation_note: string;
}

export interface AdvisorStockDetailResponse {
  stock: AdvisorStockCard;
  basics: SimpleCompanyBasics;
  price_history: SimplePricePoint[];
  active_upper_circuit: number;
  active_lower_circuit: number;
}

export interface InvestmentPlanRequest {
  symbol: string;
  budget_npr: number;
  entry_price?: number;
  target_price?: number;
  stop_loss_price?: number;
}

export interface InvestmentPlanResponse {
  symbol: string;
  budget_npr: number;
  entry_price: number;
  target_price: number;
  stop_loss_price: number;
  shares: number;
  actual_invested_npr: number;
  unused_cash_npr: number;
  buy_brokerage_npr: number;
  buy_sebon_npr: number;
  buy_dp_npr: number;
  total_buy_fees_npr: number;
  wacc_per_share: number;
  expected_gross_sell_npr: number;
  sell_fees_at_target_npr: number;
  cgt_at_target_npr: number;
  expected_net_profit_npr: number;
  expected_net_return_pct: number;
  max_loss_npr: number;
  max_loss_pct: number;
  small_ticket_warning: boolean;
  warning_message: string | null;
}

export interface ReoptimizeResponse {
  status: string;
  stocks_optimized: number;
  message: string;
}

export async function fetchAdvisorOverview(): Promise<AdvisorOverviewResponse> {
  const res = await fetch(`${API_BASE_URL}/api/advisor/overview`, {
    cache: "no-store",
  });
  return handleJson<AdvisorOverviewResponse>(res);
}

export async function fetchAdvisorStockDetail(
  symbol: string,
  lookbackDays = 90
): Promise<AdvisorStockDetailResponse> {
  const res = await fetch(
    `${API_BASE_URL}/api/advisor/stock/${encodeURIComponent(symbol)}?lookback_days=${lookbackDays}`,
    { cache: "no-store" }
  );
  return handleJson<AdvisorStockDetailResponse>(res);
}

export async function calculateInvestmentPlan(
  payload: InvestmentPlanRequest
): Promise<InvestmentPlanResponse> {
  const res = await fetch(`${API_BASE_URL}/api/advisor/calculate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleJson<InvestmentPlanResponse>(res);
}

export async function reoptimizeStockParams(): Promise<ReoptimizeResponse> {
  const res = await fetch(`${API_BASE_URL}/api/advisor/reoptimize`, {
    method: "POST",
  });
  return handleJson<ReoptimizeResponse>(res);
}

export async function syncLiveNepse(): Promise<LiveSyncResponse> {
  const res = await fetch(`${API_BASE_URL}/api/advisor/sync-live`, {
    method: "POST",
  });
  return handleJson<LiveSyncResponse>(res);
}
